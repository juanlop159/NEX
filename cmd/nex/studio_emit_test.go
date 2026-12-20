package main

import (
	"math"
	"testing"
)

func TestEmission(t *testing.T) {
	z := []float64{0, 0, 1}
	a := []float64{0, 0, 1, 0, .2, 2, 1, .5}
	h := []float64{0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0}
	// Front-facing hit and an unobstructed ray which missed the dome.
	d := studioEmit(h, z, append(a, a...)).arr()
	for i, v := range []float64{4, 2, 1, 0, 0, 0} {
		if d[i] != v {
			t.Fatal(i, d[i])
		}
	}
	// A tilted normal bisects camera and emitter. At the middle of
	// the transition, a disk has exactly half its peak radiance.
	for _, x := range []float64{.05, .15} {
		c := math.Sqrt(1 - x*x)
		hit := []float64{0, 0, x, 0, c, c}
		intensity := studioEmit(hit, z, a).arr()[0]
		expected := 0.
		if x == .05 {
			expected = 1
		}
		if math.Abs(intensity-expected) > 1e-12 {
			t.Fatal(x, intensity)
		}
	}
	// Even a broad disk cannot backlight an outward-facing surface.
	if studioEmit(h, z, []float64{.8, 0, -.6, 0, 2, 3, 2, 1}).arr()[0] != 0 {
		t.Fatal("back light")
	}
}
func TestEmissionReject(t *testing.T) {
	a := []float64{0, 0, 1, .2, .3, 1, 1, 1}
	h := []float64{0, 0, 0, 0, 1, 1}
	z := []float64{0, 0, 1}
	for _, call := range []func(){
		func() { studioEmit(h[:5], z, a) },
		func() { studioEmit(h, z, a[:7]) },
		func() { studioEmit(h, []float64{0, 0, -1}, a) },
		func() { studioEmit([]float64{0, 0, 1, 0, 0, 0}, z, a) },
		func() { studioEmit(h, z, []float64{1, 0, 0, 0, 0, 1, 2, 3}) },
		func() { studioEmit(h, z, []float64{0, 0, 1, 0, .1, math.NaN(), 1, 1}) },
		func() { studioEmit(h, z, []float64{0, 0, 0, .1, .2, 1, 1, 1}) },
	} {
		func() {
			defer func() {
				if _, ok := recover().(string); !ok {
					t.Fatal("expected emission error")
				}
			}()
			call()
		}()
	}
}
