//go:build nexscene

// Adapted from Go 1.23 math/sin.go and math/exp_arm64.s.
// Copyright 2011, 2017 The Go Authors. All rights reserved.
// See SCENE_MATH_LICENSE for the BSD license and original notices.
package main

import "math"

// The scene build fixes the location of each rounding operation in the
// hosted scalar lighting and motion functions. Never round a trajectory
// to a decimal grid. Outside the bounded domain use the host library.
func sceneSin(x float64) float64 { return sceneTrig(x, false) }
func sceneCos(x float64) float64 { return sceneTrig(x, true) }

func sceneTrig(x float64, cosine bool) float64 {
	a := math.Abs(x)
	if !(a > 0 && a < 1<<20) {
		if cosine {
			return math.Cos(x)
		}
		return math.Sin(x)
	}
	// Reduce to [-pi/4,pi/4], using three parts of the quadrant.
	q := (int(a*(4/math.Pi)) + 1) >> 1
	j := float64(2 * q)
	z := math.FMA(-j, 7.85398125648498535156e-1, a)
	z = math.FMA(-j, 3.77489470793079817668e-8, z)
	z = math.FMA(-j, 2.69515142907905952645e-15, z)
	if cosine {
		q++
	}
	t := z * z
	var result float64
	if q&1 == 0 {
		p := math.FMA(1.58962301576546568060e-10, t, -2.50507477628578072866e-8)
		p = math.FMA(p, t, 2.75573136213857245213e-6)
		p = math.FMA(p, t, -1.98412698295895385996e-4)
		p = math.FMA(p, t, 8.33333333332211858878e-3)
		p = math.FMA(p, t, -1.66666666666666307295e-1)
		result = math.FMA(z*t, p, z)
	} else {
		p := math.FMA(-1.13585365213876817300e-11, t, 2.08757008419747316778e-9)
		p = math.FMA(p, t, -2.75573141792967388112e-7)
		p = math.FMA(p, t, 2.48015872888517045348e-5)
		p = math.FMA(p, t, -1.38888888888730564116e-3)
		p = math.FMA(p, t, 4.16666666666665929218e-2)
		result = math.FMA(t*t, p, 1-0.5*t)
	}
	if (q&2 != 0) != (!cosine && x < 0) {
		return -result
	}
	return result
}

func sceneExp(x float64) float64 {
	if !(x >= -700 && x <= 700) {
		return math.Exp(x)
	}
	if math.Abs(x) < 0x1p-28 {
		return 1 + x
	}
	k := int(math.FMA(x, math.Log2E, math.Copysign(0.5, x)))
	hi := math.FMA(float64(-k), 6.93147180369123816490e-1, x)
	lo := float64(k) * 1.90821492927058770002e-10
	r := hi - lo
	sq := r * r
	p := math.FMA(sq, 4.13813679705723846039e-08, -1.65339022054652515390e-06)
	p = math.FMA(sq, p, 6.61375632143793436117e-05)
	p = math.FMA(sq, p, -2.77777777770155933842e-03)
	p = math.FMA(sq, p, 1.66666666666666657415e-01)
	c := math.FMA(-sq, p, r)
	return math.Ldexp(1-((lo-r*c/(2-c))-hi), k)
}
