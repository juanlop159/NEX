//go:build nexvision && cgo && darwin && arm64

package main

/*
#cgo LDFLAGS: -framework Accelerate
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <signal.h>
#include <pthread.h>

// Both matrix products have a unit inner stride. The padded row strides
// permit an interleaved attention head and a panel of output channels.
static int vision_mm(int m, int n, int k, double *x, int dx, double *w, int dw,
                      double *out, int dy, int transpose) {
    // On M4, a Go preemption signal delivered during dgemm can corrupt
    // complete rows. Defer only SIGURG, only on this calling thread and
    // only for this BLAS operation. Preserve the previous mask exactly.
    sigset_t blocked, before;
    if (sigemptyset(&blocked) || sigaddset(&blocked, SIGURG) ||
        pthread_sigmask(SIG_BLOCK, &blocked, &before)) return 0;
    cblas_dgemm(CblasRowMajor, CblasNoTrans, transpose ? CblasTrans : CblasNoTrans,
                m,n,k,1.0,x,dx,w,dw,0.0,out,dy);
    return pthread_sigmask(SIG_SETMASK, &before, NULL) == 0;
}

// Source is little-endian, possibly unaligned. Apple Silicon only.
// Exponent checks happen before conversion, also for signaling NaNs.
static int vision_pack(const char *bytes, int width, int count, double *dst) {
    for (int i=0; i<count; ++i) {
        if (width==2) {
            uint16_t bits; memcpy(&bits,bytes+2*i,2);
            if ((bits & 0x7c00)==0x7c00) return 0;
            _Float16 x; memcpy(&x,&bits,2);
            dst[i]=(double)x;
        } else {
            uint32_t bits; memcpy(&bits,bytes+4*i,4);
            if ((bits & 0x7f800000)==0x7f800000) return 0;
            float x; memcpy(&x,&bits,4);
            dst[i]=(double)x;
        }
    }
    return 1;
}
*/
import "C"

import "unsafe"

// Backend only; shared graph operations and shape checks live in vision_host.go.
func visBackendMM(m,n,k int,x []float64,dx int,w []float64,dw int,y []float64,dy int,tr bool) bool {
    flag:=0
    if tr {flag=1}
    return C.vision_mm(C.int(m), C.int(n), C.int(k), (*C.double)(&x[0]), C.int(dx), (*C.double)(&w[0]), C.int(dw), (*C.double)(&y[0]), C.int(dy), C.int(flag)) == 1
}
func visBackendPack(raw string,width,count int,dst []float64) bool {
    return C.vision_pack((*C.char)(unsafe.Pointer(unsafe.StringData(raw))), C.int(width), C.int(count), (*C.double)(&dst[0])) == 1
}
