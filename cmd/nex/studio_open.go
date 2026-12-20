package main

import "math"

// Sliding extrema with a clipped window. Each position enters a monotone
// queue once. Storage is reused across all scan lines and both operators.
func extrema(src, dst []float64, n, lines, stride, advance, radius int, low bool, queue []int) {
	for line := 0; line < lines; line++ {
		head, tail, next := 0, 0, 0
		base := line * advance
		for x := 0; x < n; x++ {
			for next < n && next <= x+radius {
				v := src[base+next*stride]
				for tail > head {
					last := src[base+queue[tail-1]*stride]
					if (low && last < v) || (!low && last > v) {
						break
					}
					tail--
				}
				queue[tail] = next
				tail++
				next++
			}
			for queue[head] < x-radius {
				head++
			}
			dst[base+x*stride] = src[base+queue[head]*stride]
		}
	}
}

// Flat grayscale opening. Erode over the rectangle, then dilate over
// the same support. Do not open each axis independently.
func studioOpen(src []float64, w, h, rx, ry int) Val {
	planeDims(w, h, len(src), 1)
	if rx < 0 || rx > w || ry < 0 || ry > h {
		fail("invalid opening radii")
	}
	for _, v := range src {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			fail("invalid opening sample")
		}
	}
	work := make([]float64, len(src))
	out := make([]float64, len(src))
	q := make([]int, max(w, h))
	extrema(src, work, w, h, 1, w, rx, true, q)
	extrema(work, out, h, w, w, 1, ry, true, q)
	extrema(out, work, w, h, 1, w, rx, false, q)
	extrema(work, out, h, w, w, 1, ry, false, q)
	return Val{A: out, K: 1}
}
