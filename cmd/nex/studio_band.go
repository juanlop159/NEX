package main

import "math"

// The scene build specifies each rounding step. Use the same row order,
// mirror boundary and kernel support on a line of any length, including
// lines shorter than the radius. Each pass writes a separate array.
func planeDims(w, h, n, c int) {
	if w < 1 || h < 1 || w > studioMaxSide || h > studioMaxSide || n != w*h*c || n > 1048576 {
		fail("invalid plane dimensions")
	}
}

func mirrorIndex(i, n int) int {
	if n == 1 {
		return 0
	}
	period := 2 * (n - 1)
	if i < 0 {
		i = -i
	}
	i %= period
	if i >= n {
		return period - i
	}
	return i
}

func filterPlane(src, work, dst []float64, w, h int, sigma float64) {
	if !(sigma >= .125 && sigma <= 32) {
		fail("invalid plane sigma")
	}
	radius := int(math.RoundToEven(8*sigma+1)) / 2
	k := make([]float64, radius+1)
	k[0] = 1
	sum := 1.
	for i := 1; i <= radius; i++ {
		k[i] = sceneExp(-float64(i*i) / (2 * sigma * sigma))
		sum += 2 * k[i]
	}
	for i := range k {
		k[i] /= sum
	}
	// Keep the central run free of per-pixel branches and row wrap.
	for y := 0; y < h; y++ {
		s, d := src[y*w:(y+1)*w], work[y*w:(y+1)*w]
		for x, v := range s {
			d[x] = v * k[0]
		}
		for i := 1; i <= radius; i++ {
			a := k[i]
			for x := 0; x < min(w, i); x++ {
				d[x] += float64(a * (s[mirrorIndex(x-i, w)] + s[mirrorIndex(x+i, w)]))
			}
			for x := i; x < w-i; x++ {
				d[x] += float64(a * (s[x-i] + s[x+i]))
			}
			for x := max(i, w-i); x < w; x++ {
				d[x] += float64(a * (s[x-i] + s[mirrorIndex(x+i, w)]))
			}
		}
	}
	for y := 0; y < h; y++ {
		d := dst[y*w : (y+1)*w]
		for x := range d {
			d[x] = k[0] * work[y*w+x]
		}
		for i := 1; i <= radius; i++ {
			u, v := w*mirrorIndex(y-i, h), w*mirrorIndex(y+i, h)
			a, b := work[u:u+w], work[v:v+w]
			c := k[i]
			for x := range d {
				d[x] += float64(c * (a[x] + b[x]))
			}
		}
	}
}

func studioPlane(src []float64, w, h int, sigma float64) Val {
	planeDims(w, h, len(src), 1)
	for _, x := range src {
		if !(math.Abs(x) <= 1e12) {
			fail("invalid plane sample")
		}
	}
	out := make([]float64, len(src))
	filterPlane(src, make([]float64, len(src)), out, w, h, sigma)
	return Val{A: out, K: 1}
}

// The argument is positive and bounded by the pixel and offset checks.
// Divide out powers of two and evaluate 2*atanh(t) for |t| <= .172.
// The omitted tail starting at t^23 is below 3e-19.
func sceneLogPixel(x float64) float64 {
	m, e := math.Frexp(x)
	if m < math.Sqrt2/2 {
		m *= 2
		e--
	}
	t := (m - 1) / (m + 1)
	a := 1. / 21
	for i := 19; i >= 1; i -= 2 {
		a = math.FMA(a, t*t, 1/float64(i))
	}
	return math.FMA(float64(e), math.Ln2, (2*t)*a)
}

// Linear combination of byte channels with a positive black pedestal.
// img_splat can register these moments in any material chart.
func studioLogMoments(rgb []float64, w, h int, black float64) Val {
	planeDims(w, h, len(rgb), 3)
	if !(black >= 1 && black <= 65535) {
		fail("invalid log offset")
	}
	out := make([]float64, len(rgb))
	for i := 0; i < len(rgb); i += 3 {
		r, g, b := rgb[i], rgb[i+1], rgb[i+2]
		if !(r >= 0 && r <= 255 && g >= 0 && g <= 255 && b >= 0 && b <= 255) {
			fail("invalid RGB value")
		}
		total := float64(299*r) + float64(587*g) + float64(114*b)
		v := sceneLogPixel(black + total/1000)
		out[i], out[i+1], out[i+2] = v, v*v, 1
	}
	return Val{A: out, K: 1}
}

// Normalized difference of Gaussians on [weighted sum, squared sum,
// mass] tuples. Hide empty or weakly supported samples at either scale.
func studioBand(moments []float64, w, h int, near, far, support, limit float64) Val {
	planeDims(w, h, len(moments), 3)
	if !(near < far && limit > 0 && limit <= 1e6) {
		fail("invalid detail band")
	}
	n := w * h
	value, mass := make([]float64, n), make([]float64, n)
	for i := range value {
		x, y, z := moments[i*3], moments[i*3+1], moments[i*3+2]
		if !(math.Abs(x) <= 1e12 && y >= 0 && y <= 1e12 && z >= 0 && z <= 1e12) {
			fail("invalid moment")
		}
		value[i], mass[i] = x, z
	}
	out := make([]float64, len(moments))
	work, dst := make([]float64, n), make([]float64, n)
	for pass, radius := range []float64{near, far} {
		filterPlane(value, work, dst, w, h, radius)
		for i, v := range dst {
			out[3*i+pass] = v
		}
		filterPlane(mass, work, dst, w, h, radius)
		for i, v := range dst {
			out[3*i+pass] /= max(1e-4, v)
		}
	}
	filterPlane(mass, work, dst, w, h, support)
	ease := func(t float64) float64 { t = clamp01(t); return t * t * (3 - 2*t) }
	for i, x := range dst {
		v := max(-limit, min(limit, out[i*3]-out[i*3+1]))
		a := ease((x-.08)/.5) * ease((mass[i]-.05)/.5)
		out[3*i], out[3*i+1], out[3*i+2] = v*a, v*v*a, a
	}
	return Val{A: out, K: 1}
}
