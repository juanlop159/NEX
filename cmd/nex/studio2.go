package main

import "math"

// Second batch of studio kernels: procedural backgrounds, warps and masks.

// lattice returns a reproducible value in [0,1) for an integer lattice point.
// Only integer arithmetic below 2^53, so the NEX reference matches exactly.
func lattice(ix, iy, seed, oct int64) float64 {
	m := int64(2147483647)
	v := ((ix*1597+iy*51749+seed*7919+oct*104729)%m + m) % m
	for i := 0; i < 3; i++ {
		v = (v * 48271) % m
	}
	return float64(v) / float64(m)
}

func noiseAt(x, y float64, seed int64, cell float64, octaves int) float64 {
	sum, tot, amp := 0.0, 0.0, 1.0
	cs := cell
	for o := 0; o < octaves; o++ {
		u, v := x/cs, y/cs
		fx, fy := math.Floor(u), math.Floor(v)
		tx, ty := u-fx, v-fy
		sx, sy := tx*tx*(3-2*tx), ty*ty*(3-2*ty)
		ix, iy := int64(fx), int64(fy)
		a := lattice(ix, iy, seed, int64(o))
		b := lattice(ix+1, iy, seed, int64(o))
		c := lattice(ix, iy+1, seed, int64(o))
		d := lattice(ix+1, iy+1, seed, int64(o))
		top := a*(1-sx) + b*sx
		bot := c*(1-sx) + d*sx
		sum += (top*(1-sy) + bot*sy) * amp
		tot += amp
		amp *= 0.5
		cs /= 2
	}
	return sum / tot
}

// sampleBilinear reads pixel-centre coordinates (px, py) with edge clamping.
func sampleBilinear(src []float64, w, h int, px, py float64, c int) float64 {
	fx, fy := px-0.5, py-0.5
	x0, y0 := math.Floor(fx), math.Floor(fy)
	tx, ty := fx-x0, fy-y0
	cl := func(v float64, n int) int {
		i := int(v)
		if v < 0 {
			return 0
		}
		if i > n-1 {
			return n - 1
		}
		return i
	}
	xa, xb := cl(x0, w), cl(x0+1, w)
	ya, yb := cl(y0, h), cl(y0+1, h)
	top := src[(ya*w+xa)*3+c]*(1-tx) + src[(ya*w+xb)*3+c]*tx
	bot := src[(yb*w+xa)*3+c]*(1-tx) + src[(yb*w+xb)*3+c]*tx
	return top*(1-ty) + bot*ty
}

func unpackRGB(c int) (float64, float64, float64) {
	return float64((c >> 16) & 255), float64((c >> 8) & 255), float64(c & 255)
}

func studioBuiltin2(s string, a []Val) Val {
	switch s {
	case "img_noise":
		w, h, seed, cell, oct := a[0].int(), a[1].int(), a[2].int(), a[3].num(), a[4].int()
		if w <= 0 || h <= 0 || w > studioMaxSide || h > studioMaxSide || !(cell >= 1 && cell <= 100000) || oct < 1 || oct > 8 {
			fail("invalid noise parameters")
		}
		out := make([]float64, w*h*3)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				v := noiseAt(float64(x)+0.5, float64(y)+0.5, int64(seed), cell, oct) * 255
				p := (y*w + x) * 3
				out[p], out[p+1], out[p+2] = v, v, v
			}
		}
		return Val{A: out, K: 1}
	case "img_gradient":
		w, h, mode := a[0].int(), a[1].int(), a[2].int()
		x0, y0, x1, y1 := a[3].num(), a[4].num(), a[5].num(), a[6].num()
		c0, c1 := a[7].int(), a[8].int()
		if w <= 0 || h <= 0 || w > studioMaxSide || h > studioMaxSide || (mode != 0 && mode != 1) || c0 < 0 || c0 > 0xFFFFFF || c1 < 0 || c1 > 0xFFFFFF {
			fail("invalid gradient")
		}
		dx, dy := x1-x0, y1-y0
		den := dx*dx + dy*dy
		if !(den > 0) || math.IsInf(den, 0) {
			fail("invalid gradient")
		}
		r0, g0, b0 := unpackRGB(c0)
		r1, g1, b1 := unpackRGB(c1)
		out := make([]float64, w*h*3)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				X, Y := float64(x)+0.5, float64(y)+0.5
				var t float64
				if mode == 0 {
					t = ((X-x0)*dx + (Y-y0)*dy) / den
				} else {
					t = math.Sqrt(((X-x0)*(X-x0) + (Y-y0)*(Y-y0)) / den)
				}
				t = clamp01(t)
				p := (y*w + x) * 3
				out[p], out[p+1], out[p+2] = r0+(r1-r0)*t, g0+(g1-g0)*t, b0+(b1-b0)*t
			}
		}
		return Val{A: out, K: 1}
	case "img_displace":
		w, h := a[1].int(), a[2].int()
		src := studioImage(a[0], w, h)
		m := studioImage(a[3], w, h)
		k := a[4].num()
		if math.IsNaN(k) || math.IsInf(k, 0) || math.Abs(k) > 10000 {
			fail("invalid displacement")
		}
		out := make([]float64, len(src))
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				p := (y*w + x) * 3
				ox := (clamp01(m[p]/255) - 0.5) * k
				oy := (clamp01(m[p+1]/255) - 0.5) * k
				for c := 0; c < 3; c++ {
					out[p+c] = sampleBilinear(src, w, h, float64(x)+0.5+ox, float64(y)+0.5+oy, c)
				}
			}
		}
		return Val{A: out, K: 1}
	case "img_affine":
		w, h := a[1].int(), a[2].int()
		src := studioImage(a[0], w, h)
		nw, nh := a[3].int(), a[4].int()
		if nw <= 0 || nh <= 0 || nw > studioMaxSide || nh > studioMaxSide {
			fail("invalid image dimensions")
		}
		var m [6]float64
		for i := range m {
			m[i] = a[5+i].num()
			if math.IsNaN(m[i]) || math.IsInf(m[i], 0) {
				fail("invalid transform")
			}
		}
		out := make([]float64, nw*nh*3)
		for y := 0; y < nh; y++ {
			for x := 0; x < nw; x++ {
				X, Y := float64(x)+0.5, float64(y)+0.5
				sx := m[0]*X + m[1]*Y + m[4]
				sy := m[2]*X + m[3]*Y + m[5]
				if sx < 0 || sx > float64(w) || sy < 0 || sy > float64(h) {
					continue // outside the source is black
				}
				for c := 0; c < 3; c++ {
					out[(y*nw+x)*3+c] = sampleBilinear(src, w, h, sx, sy, c)
				}
			}
		}
		return Val{A: out, K: 1}
	case "img_mix":
		d, sr, mk := a[0].arr(), a[1].arr(), a[2].arr()
		if len(d) != len(sr) || len(d) != len(mk) || len(d)%3 != 0 {
			fail("invalid mix")
		}
		out := make([]float64, len(d))
		for i := range d {
			out[i] = d[i] + (sr[i]-d[i])*clamp01(mk[i]/255)
		}
		return Val{A: out, K: 1}
	case "img_threshold":
		src := a[0].arr()
		t, knee := a[1].num(), a[2].num()
		if len(src)%3 != 0 || math.IsNaN(t+knee) || knee < 0 {
			fail("invalid threshold")
		}
		k := math.Max(knee, 1e-6)
		out := make([]float64, len(src))
		for i := 0; i < len(src); i += 3 {
			lum := (0.2126*src[i] + 0.7152*src[i+1] + 0.0722*src[i+2]) / 255
			wgt := clamp01((lum-t)/k + 0.5)
			out[i], out[i+1], out[i+2] = src[i]*wgt, src[i+1]*wgt, src[i+2]*wgt
		}
		return Val{A: out, K: 1}
	case "img_chroma":
		w, h := a[1].int(), a[2].int()
		src := studioImage(a[0], w, h)
		sx, sy := a[3].num(), a[4].num()
		if math.IsNaN(sx+sy) || math.IsInf(sx+sy, 0) || math.Abs(sx) > 10000 || math.Abs(sy) > 10000 {
			fail("invalid chroma shift")
		}
		out := make([]float64, len(src))
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				X, Y := float64(x)+0.5, float64(y)+0.5
				p := (y*w + x) * 3
				out[p] = sampleBilinear(src, w, h, X+sx, Y+sy, 0)
				out[p+1] = src[p+1]
				out[p+2] = sampleBilinear(src, w, h, X-sx, Y-sy, 2)
			}
		}
		return Val{A: out, K: 1}
	}
	fail("unknown studio builtin %s", s)
	return Val{}
}
