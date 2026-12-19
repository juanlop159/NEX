package main

import "math"

// img_surface(base, w, h, texture, tw, th, uvCoverage) samples a material
// as seen through a projected chart. Texel centres are at half integers.
// Three arbitrary signed channels allow linear colours or detail residuals.
// Filter only along minified directions of the local footprint. The sample
// pattern grows continuously from a point up to a bounded 4x4 quadrature.
func studioSurface(base []float64, w, h int, texture []float64, tw, th int, field []float64) Val {
	if w < 1 || h < 1 || w > studioMaxSide || h > studioMaxSide || tw < 1 || th < 1 ||
		tw > studioMaxSide || th > studioMaxSide || w*h > 4194304 || tw*th > 4194304 ||
		len(base) != 3*w*h || len(texture) != 3*tw*th || len(field) != len(base) {
		fail("invalid surface layout")
	}
	for _, values := range [][]float64{base, texture} {
		for _, v := range values {
			if !(math.Abs(v) <= 1e12) {
				fail("invalid surface channel")
			}
		}
	}
	for i := 0; i < len(field); i += 3 {
		if !(math.Abs(field[i]) <= 1e6 && math.Abs(field[i+1]) <= 1e6 &&
			field[i+2] >= 0 && field[i+2] <= 1) {
			fail("invalid surface coordinate or coverage")
		}
	}
	out := append([]float64(nil), base...)
	for k := 0; k < w*h; k++ {
		i := 3 * k
		u, v, a := field[i], field[i+1], field[i+2]
		if a == 0 || u < 0 || u > float64(tw) || v < 0 || v > float64(th) {
			continue
		}
		x, y := k%w, k/w
		// Reject invisible neighbours at chart boundaries. An isolated
		// texel has a point footprint, with no gradient across a cut.
		derivative := func(step, coord, n int) (float64, float64) {
			l, r := i, i
			if coord > 0 && field[i-step+2] > 0 {
				l -= step
			}
			if coord+1 < n && field[i+step+2] > 0 {
				r += step
			}
			if r == l {
				return 0, 0
			}
			s := float64(step) / float64(r-l)
			return (field[r] - field[l]) * s, (field[r+1] - field[l+1]) * s
		}
		xu, xv := derivative(3, x, w)
		yu, yv := derivative(3*w, y, h)
		// Principal axes of J J^T. Subtract the reconstruction texel
		// already covered by bilinear interpolation to avoid magnification blur.
		p, q, r := xu*xu+yu*yu, xv*xv+yv*yv, xu*xv+yu*yv
		gap := math.Hypot(p-q, 2*r)
		axis := func(e float64) float64 { return math.Sqrt(min(16, max(0, e-1))) }
		major, minor := axis(.5*(p+q+gap)), axis(.5*(p+q-gap))
		c, s := 1., 0.
		if major > 0 {
			s, c = math.Sincos(.5 * math.Atan2(2*r, p-q))
		}
		n, m := 1, 1
		if major > 0 {
			n = 4
		}
		if minor > 0 {
			m = 4
		}
		var sum [3]float64
		for row := 0; row < m; row++ {
			dy := ((float64(row)+.5)/float64(m) - .5) * minor
			for col := 0; col < n; col++ {
				dx := ((float64(col)+.5)/float64(n) - .5) * major
				X := min(float64(tw-1), max(0, u-.5+dx*c-dy*s))
				Y := min(float64(th-1), max(0, v-.5+dx*s+dy*c))
				j, b := int(X), int(Y)
				du, dv := X-float64(j), Y-float64(b)
				tl, tr := 3*(b*tw+j), 3*(b*tw+min(j+1, tw-1))
				bottom := 3 * tw * min(1, th-1-b)
				for z := 0; z < 3; z++ {
					t, f := tl+z, tr+z
					top := texture[t] + du*(texture[f]-texture[t])
					low := texture[t+bottom] + du*(texture[f+bottom]-texture[t+bottom])
					sum[z] += top + dv*(low-top)
				}
			}
		}
		for z, v := range sum {
			out[i+z] = (1-a)*base[i+z] + a*(v/float64(n*m))
		}
	}
	return Val{A: out, K: 1}
}
