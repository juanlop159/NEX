#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static int bounded(const char *s, int lo, int hi) {
    char *end;
    long value = strtol(s, &end, 10);
    if (end == s || *end || value < lo || value > hi) {
        fprintf(stderr, "Invalid integer: %s\n", s);
        exit(2);
    }
    return (int)value;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 6) {
            fprintf(stderr, "Usage: tide shader.metal WIDTH FIRST COUNT GRID\n");
            return 2;
        }
        unsigned w = bounded(argv[2], 96, 3840), h = w*9/16;
        unsigned start = bounded(argv[3], 0, 64), count = bounded(argv[4], 1, 65);
        unsigned grid = bounded(argv[5], 1, 4);
        if (w%16 || start+count>65 || (grid!=1 && grid!=4)) return 2;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { fprintf(stderr, "Metal unavailable\n"); return 1; }
        NSError *error = nil;
        NSString *source = [NSString stringWithContentsOfFile:@(argv[1])
                            encoding:NSUTF8StringEncoding error:&error];
        if (!source) { NSLog(@"%@",error); return 1; }
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:options error:&error];
        id<MTLFunction> fn = [lib newFunctionWithName:@"tide"];
        if (!fn) { NSLog(@"Missing tide: %@",error); return 1; }
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLBuffer> output = [device newBufferWithLength:w*h*4 options:MTLResourceStorageModeShared];
        if (!pipeline || !queue || !output) { NSLog(@"Metal setup failed: %@",error); return 1; }
        fprintf(stderr, "%s %ux%u grid %u\n",device.name.UTF8String,w,h,grid);
        for (unsigned i=start; i<start+count; ++i) @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!enc) return 1;
            unsigned job[] = {w,h,i,grid};
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:output offset:0 atIndex:0];
            [enc setBytes:job length:sizeof(job) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((w+15)/16,(h+7)/8,1)
                threadsPerThreadgroup:MTLSizeMake(16,8,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@",cmd.error); return 1; }
            fprintf(stderr, "%u %.9f\n",i,cmd.GPUEndTime-cmd.GPUStartTime);
            if (fwrite(output.contents,1,output.length,stdout)!=output.length) return 1;
        }
        return fflush(stdout) != 0;
    }
}
