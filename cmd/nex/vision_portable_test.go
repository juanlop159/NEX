//go:build nexvisionportable && !(nexvision && cgo && darwin && arm64)

package main

import (
    "math"
    "runtime"
    "testing"
)

// Non-contiguous row strides and column slices mirror interleaved heads.
// Work exceeds the parallel dispatch threshold. Repetition and workers
// must not affect any result or untouched padding.
func TestVisionPortableMMStrides(t *testing.T) {
    const m,n,k=73,71,211
    const dx,dw,dy=k+3,k+5,n+7
    x:=vseq(m*dx).A
    wt:=vseq(n*dw).A
    const dw2=n+9
    w:=vseq(k*dw2).A
    old:=runtime.GOMAXPROCS(0)
    defer runtime.GOMAXPROCS(old)
    for _,tr:=range []bool{true,false} {
        right,stride:=w,dw2
        if tr {right,stride=wt,dw}
        want:=make([]float64,m*dy)
        for i:=range want {want[i]=-123}
        for i:=0;i<m;i++ {
            for j:=0;j<n;j++ {
                sum:=0.0
                for l:=0;l<k;l++ {
                    var v float64
                    if tr {v=right[j*stride+l]} else {v=right[l*stride+j]}
                    sum+=float64(x[i*dx+l]*v)
                }
                want[i*dy+j]=sum
            }
        }
        for _,workers:=range []int{1,2,8} {
            runtime.GOMAXPROCS(workers)
            for rep:=0;rep<2;rep++ {
                got:=make([]float64,m*dy)
                for i:=range got {got[i]=-123}
                visMM(m,n,k,x,dx,right,stride,got,dy,tr)
                for i,v:=range got {
                    if math.Float64bits(v)!=math.Float64bits(want[i]) {
                        t.Fatalf("tr=%v workers=%d rep=%d offset=%d got=%g want=%g",tr,workers,rep,i,v,want[i])
                    }
                }
            }
        }
    }
}
func TestVisionPortablePacking(t *testing.T) {
    for i:=0;i<65536;i++ {
        bits:=uint16(i)
        v,ok:=visHalf(bits)
        want,valid:=halfReference(bits)
        if ok!=valid || (ok && v!=want) {t.Fatalf("half %04x got %g/%v want %g/%v",bits,v,ok,want,valid)}
        if i==0x8000 && !math.Signbit(v) {t.Fatal("negative zero lost")}
    }
    dst:=make([]float64,1)
    for _,raw:=range []string{"\x00\x00\x80\x7f","\x00\x00\x80\xff","\x01\x00\xc0\x7f"} {
        if visBackendPack(raw,4,1,dst){t.Fatal("nonfinite float accepted")}
    }
    if !visBackendPack("\x00\x00\x00\x80",4,1,dst)||!math.Signbit(dst[0]){t.Fatal("negative float zero lost")}
    if visBackendPack("a",2,1,dst)||visBackendPack("abcd",3,1,dst)||visBackendPack("abcd",4,2,dst){t.Fatal("bad panel accepted")}
}
