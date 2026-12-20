package main

import "math"

// ray_emit receives the records of ray_dome, the same outward view, and
// up to 32 angular disks in the surface's coordinate system. Falloff is
// smooth between inner and outer chord lengths on the unit sphere.
func studioEmit(hits, view, lamps []float64) Val {
	if len(hits) == 0 || len(hits)%6 != 0 || len(hits) > 1048576 ||
		len(view) != 3 || len(lamps) == 0 || len(lamps)%8 != 0 || len(lamps) > 256 {
		fail("invalid ray lighting layout")
	}
	unit := func(v []float64) bool {
		return math.Abs(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]-1) <= 1e-6
	}
	if !unit(view) {
		fail("invalid ray lighting view")
	}
	for i := 0; i < len(lamps); i += 8 {
		l := lamps[i : i+8]
		if !unit(l) || !(l[3] >= 0 && l[3] < l[4] && l[4] <= 2) {
			fail("invalid angular disk")
		}
		for _, v := range l[5:] {
			if !(v >= 0 && v <= 1e6) {
				fail("invalid lamp radiance")
			}
		}
	}
	out := make([]float64, len(hits)/2)
	for i := 0; i < len(hits); i += 6 {
		h := hits[i : i+6]
		if h[5] == 0 {
			if h[0] != 0 || h[1] != 0 || h[2] != 0 || h[3] != 0 || h[4] != 0 {
				fail("invalid ray miss")
			}
			continue
		}
		x, y, z, c := h[2], h[3], h[4], h[5]
		if !unit(h[2:]) || !(c > 0 && c <= 1.000001 && math.Abs(c-(x*view[0]+y*view[1]+z*view[2])) <= 2e-6) {
			fail("inconsistent reflected view")
		}
		rx, ry, rz := 2*c*x-view[0], 2*c*y-view[1], 2*c*z-view[2]
		for j := 0; j < len(lamps); j += 8 {
			l := lamps[j : j+8]
			if x*l[0]+y*l[1]+z*l[2] <= 0 {
				continue
			}
			a, b, d := rx-l[0], ry-l[1], rz-l[2]
			r2 := a*a + b*b + d*d
			if r2 >= l[4]*l[4] {
				continue
			}
			t := clamp01((l[4] - math.Sqrt(r2)) / (l[4] - l[3]))
			weight := t * t * (3 - 2*t)
			for k := 0; k < 3; k++ {
				out[i/2+k] += weight * l[k+5]
			}
		}
	}
	return Val{A: out, K: 1}
}
