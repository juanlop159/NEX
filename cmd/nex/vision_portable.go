//go:build nexvisionportable && !(nexvision && cgo && darwin && arm64)

package main

import (
    "math"
    "runtime"
    "sync"
)

// Pure Go reference backend. Each output row has exactly one writer.
// Every individual dot product accumulates in ascending inner-index order;
// explicit conversion separates multiply from addition (no FMA contract).
// No transposed matrix copy, score matrix growth, CGO or external BLAS.
func visBackendMM(m,n,k int,x []float64,dx int,w []float64,dw int,y []float64,dy int,tr bool) bool {
    rows:=func(first,last int) {
        for i:=first;i<last;i++ {
            xr:=x[i*dx:i*dx+k]
            yr:=y[i*dy:i*dy+n]
            if tr {
                for j:=0;j<n;j++ {
                    wr:=w[j*dw:j*dw+k]
                    sum:=0.0
                    for l,v:=range xr {sum+=float64(v*wr[l])}
                    yr[j]=sum
                }
            } else {
                clear(yr)
                // Column tiles retain locality; each scalar's summation order is unchanged.
                const tile=64
                for j:=0;j<n;j+=tile {
                    end:=min(n,j+tile)
                    for l,v:=range xr {
                        wr:=w[l*dw+j:l*dw+end]
                        dst:=yr[j:end]
                        for u,b:=range wr {dst[u]+=float64(v*b)}
                    }
                }
            }
        }
    }
    workers:=min(m,min(8,runtime.GOMAXPROCS(0)))
    if workers<=1 || int64(m)*int64(n)*int64(k)<1_000_000 {rows(0,m);return true}
    var wg sync.WaitGroup
    for i:=0;i<workers;i++ {
        first,last:=m*i/workers,m*(i+1)/workers
        wg.Add(1)
        go func(first,last int){defer wg.Done();rows(first,last)}(first,last)
    }
    wg.Wait()
    return true
}

func visHalf(bits uint16) (float64,bool) {
    sign:=bits&0x8000!=0
    exp:=int((bits>>10)&31)
    mant:=int(bits&1023)
    if exp==31{return 0,false}
    var x float64
    if exp==0{x=math.Ldexp(float64(mant),-24)}else{x=math.Ldexp(float64(1024+mant),exp-25)}
    if sign{x=math.Copysign(x,-1)}
    return x,true
}
func visBackendPack(raw string,width,count int,dst []float64) bool {
    if (width!=2 && width!=4)||count<0||count>len(dst)||len(raw)!=width*count{return false}
    for i:=0;i<count;i++ {
        off:=i*width
        if width==2 {
            bits:=uint16(raw[off])|uint16(raw[off+1])<<8
            v,ok:=visHalf(bits);if !ok{return false};dst[i]=v
        } else {
            bits:=uint32(raw[off])|uint32(raw[off+1])<<8|uint32(raw[off+2])<<16|uint32(raw[off+3])<<24
            if bits&0x7f800000==0x7f800000{return false}
            dst[i]=float64(math.Float32frombits(bits))
        }
    }
    return true
}
