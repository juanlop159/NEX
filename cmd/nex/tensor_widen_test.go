package main

import (
	"math"
	"testing"
)

func TestWidenAll16BitPatterns(t *testing.T) {
	for b := uint32(0); b < 65536; b++ {
		got,ok := widenBits(b,10,5,15)
		want,valid := halfReference(uint16(b))
		if ok != valid || (ok && math.Float64bits(got) != math.Float64bits(want)) {
			t.Fatalf("F16 %04x got %g/%v expected %g/%v",b,got,ok,want,valid)
		}
		got,ok = widenBits(b,7,8,127)
		want = float64(math.Float32frombits(b<<16))
		valid = !math.IsNaN(want) && !math.IsInf(want,0)
		if want == 0 { want = 0 }
		if ok != valid || (ok && math.Float64bits(got) != math.Float64bits(want)) {
			t.Fatalf("BF16 %04x got %g/%v expected %g/%v",b,got,ok,want,valid)
		}
	}
}

func TestWidenF32Patterns(t *testing.T) {
	x := uint32(0x23c827ab)
	for i:=0;i<100000;i++ {
		x ^= x<<13; x ^= x>>17; x ^= x<<5
		got,ok := widenBits(x,23,8,127)
		want := float64(math.Float32frombits(x))
		valid := !math.IsNaN(want) && !math.IsInf(want,0)
		if want == 0 { want = 0 }
		if ok != valid || (ok && math.Float64bits(got) != math.Float64bits(want)) {
			t.Fatalf("F32 %08x got %g/%v expected %g/%v",x,got,ok,want,valid)
		}
	}
}

// Independent half reference uses arithmetic rather than binary64 fields.
func halfReference(b uint16) (float64,bool) {
	e := (b>>10)&31
	f := b&1023
	if e == 31 { return 0,false }
	v := math.Ldexp(float64(f),-24)
	if e != 0 { v = math.Ldexp(float64(1024+f),int(e)-25) }
	if b>>15 != 0 && v != 0 { v = -v }
	return v,true
}

