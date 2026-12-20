package main

import (
	"math"
	"testing"
)

func TestSplatEdges(t *testing.T) {
	base := []float64{-2, 4, 1}
	for _, tc := range []struct {
		u, v, a float64
		masses  [4]float64
	}{
		{1, 1, .5, [4]float64{.125, .125, .125, .125}},
		{.75, 1, 1, [4]float64{.375, .125, .375, .125}},
		{0, 0, 1, [4]float64{1}},
		{2, 2, .25, [4]float64{0, 0, 0, .25}},
		{2.0001, 2, 1, [4]float64{}},
		{1, 1, 0, [4]float64{}},
	} {
		out := studioSplat(base, 1, 1, 2, 2, []float64{tc.u, tc.v, tc.a}).arr()
		for i, w := range tc.masses {
			for j, x := range base {
				if out[3*i+j] != w*x {
					t.Fatal(tc, out)
				}
			}
		}
	}
}

func TestSplatAdjoint(t *testing.T) {
	// Shear, minification, overlap, zero coverage, skipped points, and
	// single-row/single-column images exercise the actual camera footprint.
	for _, size := range [][4]int{{17, 14, 49, 20}, {1, 7, 1, 5}, {13, 1, 1, 1}, {6, 8, 4, 9}} {
		w, h, tw, th := size[0], size[1], size[2], size[3]
		signal, texture, field := make([]float64, 3*w*h), make([]float64, 3*tw*th), make([]float64, 3*w*h)
		for i := range texture {
			texture[i] = math.Cos(float64(i) * .62)
		}
		total := 0.
		for i := 0; i < w*h; i++ {
			x, y := float64(i%w), float64(i/w)
			u, v := 2.2*x+.35*y, .85*y+.73*x
			if tw == 1 {
				u = .4
			}
			if th == 1 {
				v = 1
			}
			a := float64(i%7) / 6
			field[3*i], field[3*i+1], field[3*i+2] = u, v, a
			signal[3*i], signal[3*i+1], signal[3*i+2] = math.Sin(x-y), x*.21-y, 1
			if u <= float64(tw) && v <= float64(th) {
				total += a
			}
		}
		s := studioSplat(signal, w, h, tw, th, field).arr()
		p := studioSurface(make([]float64, len(signal)), w, h, texture, tw, th, field).arr()
		left, right, mass := 0., 0., 0.
		for i := range p {
			left += p[i] * signal[i]
		}
		for i := range s {
			right += s[i] * texture[i]
			if i%3 == 2 {
				mass += s[i]
			}
		}
		if !(math.Abs(left-right) < 1e-10 && math.Abs(mass-total) < 1e-10) {
			t.Fatal(size, left, right, mass, total)
		}
	}
}

func TestSplatReject(t *testing.T) {
	v := []float64{1, 1, 1}
	for _, call := range []func(){
		func() { studioSplat(v, 1, 1, 4000, 4000, v) },
		func() { studioSplat(v, 1, 1, 1, -1, v) },
		func() { studioSplat(v[:1], 1, 1, 1, 1, v) },
		func() { studioSplat(v, 1, 1, 1, 1, []float64{0, 0, math.NaN()}) },
		func() { studioSplat([]float64{0, math.Inf(1), 0}, 1, 1, 1, 1, v) },
	} {
		func() {
			defer func() {
				if _, ok := recover().(string); !ok {
					t.Fatal("expected rejection")
				}
			}()
			call()
		}()
	}
}
