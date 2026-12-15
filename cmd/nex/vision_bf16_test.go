//go:build (nexvision && cgo && darwin && arm64) || nexvisionportable

package main

import (
    "encoding/binary"
    "math"
    "testing"
)
func TestVisionBF16(t *testing.T) {
    // Exact independent exponent/mantissa decomposition for every encoding.
    // Includes signed zeros and subnormal values, rejects exponent 255.
    for i:=0;i<65536;i++ {
        b:=uint16(i);e:=int((b>>7)&255);m:=int(b&127)
        dst:=[]float64{123}
        ok:=visDecodePanel(string(binary.LittleEndian.AppendUint16(nil,b)),"BF16",1,dst)
        if e==255 {
            if ok {t.Fatalf("nonfinite BF16 accepted: %04x",b)}
            continue
        }
        want:=math.Ldexp(float64(m),-133)
        if e!=0 {want=math.Ldexp(float64(128+m),e-134)}
        if b&0x8000!=0 {want=math.Copysign(want,-1)}
        if !ok || math.Float64bits(dst[0])!=math.Float64bits(want) {t.Fatalf("%04x got %g want %g",b,dst[0],want)}
    }
    // Two output-row panels; HWC input and OI weight layout.
    p:=listval()
    for _,row:=range [][]uint16{{0x3f80,0xbf80,0x4000},{0x3f00,0x3f80,0xc000}} {
        raw:=[]byte{}
        for _,b:=range row {raw=binary.LittleEndian.AppendUint16(raw,b)}
        *p.L=append(*p.L,stringval(string(raw)))
    }
    x:=varr([]float64{1,2,3,-2,4,1});bias:=varr([]float64{.25,-.5})
    got:=visionAffine([]Val{x,p,stringval("BF16"),bias,vnum(2),vnum(1),vnum(3),vnum(2),vnum(1),vnum(1)})
    vequal(t,got.A,[]float64{5.25,-4,-3.75,.5},0)
    if visDecodePanel("x","BF16",1,make([]float64,1)) {t.Fatal("truncated panel accepted")}
}
