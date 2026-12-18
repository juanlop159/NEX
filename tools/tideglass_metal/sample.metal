
kernel void tide(device uchar4 *pixels [[buffer(0)]],
                 constant uint4 &job [[buffer(1)]],
                 uint2 pos [[thread_position_in_grid]]) {
    uint w = job.x, h = job.y, frame = job.z, grid = job.w;
    if (pos.x >= w || pos.y >= h) return;
    float3 sum = 0;
    float a[9], l[12];
    // Grid 1 matches the reference. Grid 4 integrates a half-frame
    // shutter and samples three refractive indices for crown-like glass.
    for (uint s=0; s<grid*grid; ++s) {
        float2 uv = (float2(s%grid,s/grid)+0.5f)/float(grid);
        float dt = grid==1 ? 0.f : (((s*7)%16+0.5f)/16.f-0.5f)*0.5f;
        float t = (float(frame%64)+dt)*(6.28318530718f/64.f);
        float3 center = float3(0.18f+0.46f*cos(t+0.36f),0.33f+0.14f*sin(t),
                               -2.92f+0.19f*sin(t+0.68f));
        float x = (pos.x+uv.x-w*0.5f)*0.81f/h;
        float y = (0.591f*h-pos.y-uv.y)*0.81f/h;
        float vignette = 1-0.64f*(x*x+y*y);
        float3 index = float3(1.506f,1.510f,1.516f);
        for (uint c=0; c<(grid==1 ? 1u : 3u); ++c) {
            tg_trace(a,l,x,y,t,center.x,center.y,center.z,grid==1 ? 1.51f : index[c],grid==4);
            if (grid==1) sum += vignette*float3(a[0],a[1],a[2]);
            else sum[c] += vignette*a[c];
        }
    }
    sum /= float(grid*grid);
    pixels[pos.y*w+pos.x] = uchar4(tg_encode(sum.r),tg_encode(sum.g),tg_encode(sum.b),255);
}
