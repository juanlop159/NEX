package main

import (
	"math"
)

const weightError = "weights: invalid or unsupported safetensors"

// Exact IEEE widening. All nonzero source subnormals are normal in binary64.
func widenBits(bits uint32, fracbits, expbits, bias int) (float64, bool) {
	expMask := uint32(1<<expbits) - 1
	ex := (bits >> fracbits) & expMask
	frac := bits & (uint32(1<<fracbits)-1)
	if ex == expMask {
		return 0, false
	}
	var v float64
	if ex == 0 {
		v = math.Ldexp(float64(frac), 1-bias-fracbits)
	} else {
		v = math.Float64frombits(uint64(int(ex)+1023-bias)<<52 | uint64(frac)<<(52-fracbits))
	}
	if v != 0 && bits>>(fracbits+expbits)&1 != 0 {
		v = -v
	}
	return v, true
}

func tensorWiden(a []Val, layout bool) Val {
	if a[0].K != 2 {
		fail(weightError)
	}
	raw := a[0].S
	integer := func(v Val, lo, hi int64) int64 {
		if v.K != 0 || !(v.N >= float64(lo) && v.N <= float64(hi) && math.Trunc(v.N) == v.N) {
			fail(weightError)
		}
		return int64(v.N)
	}
	offset := integer(a[1], 0, int64(len(raw)))
	fracbits, expbits, bias, width := 23, 8, 127, int64(4)
	var count, ci int64
	if layout {
		ci = integer(a[2], 1, 1048576)
		co := integer(a[3], 1, 1048576)
		count = ci*co*9
	} else {
		if a[2].K != 2 {
			fail(weightError)
		}
		switch a[2].S {
		case "F32":
		case "F16":
			fracbits, expbits, bias, width = 10, 5, 15, 2
		case "BF16":
			fracbits, width = 7, 2
		default:
			fail(weightError)
		}
		count = integer(a[3], 1, 1048576)
	}
	if count > 1048576 || count*width > int64(len(raw))-offset {
		fail(weightError)
	}
	out := make([]float64, count)
	for i := int64(0); i < count; i++ {
		at := offset+i*width
		// Assemble from bytes of a string; no full-buffer []byte copy.
		bits := uint32(raw[at]) | uint32(raw[at+1])<<8
		if width == 4 {
			bits |= uint32(raw[at+2])<<16 | uint32(raw[at+3])<<24
		}
		value, ok := widenBits(bits,fracbits,expbits,bias)
		if !ok {
			fail(weightError)
		}
		j := i
		if layout {
			j = (i/(ci*9)*9+i%9)*ci+i/9%ci
		}
		out[j] = value
	}
	return Val{K:1,A:out}
}

