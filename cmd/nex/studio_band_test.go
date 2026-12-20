package main

import (
	"math"
	"slices"
	"testing"
)

func TestPlaneMirror(t *testing.T) {
	for _, d := range [][2]int{{1, 1}, {1, 5}, {4, 1}, {4, 3}, {21, 17}} {
		w, h := d[0], d[1]
		a := make([]float64, w*h)
		for i := range a {
			a[i] = math.Sin(float64(i)*.19) - .27
		}
		saved := slices.Clone(a)
		for _, sg := range []float64{.125, .60, 2, 3.5, 7} {
			out := studioPlane(a, w, h, sg).arr()
			// Independent direct 2D integral with repeated reflection.
			fold := func(k, n int) int {
				if n == 1 {
					return 0
				}
				for k < 0 || k >= n {
					if k < 0 {
						k = -k
					} else {
						k = 2*n - 2 - k
					}
				}
				return k
			}
			r := int(math.RoundToEven(sg*8+1)) / 2
			for i, v := range out {
				sum, count := 0., 0.
				for y := -r; y <= r; y++ {
					for x := -r; x <= r; x++ {
						e := math.Exp(-float64(x*x+y*y) / (2 * sg * sg))
						count += e
						sum += a[fold(i/w+y, h)*w+fold(i%w+x, w)] * e
					}
				}
				if math.Abs(v-sum/count) > 4e-14 {
					t.Fatalf("direct convolution %v at %d sigma %v", d, i, sg)
				}
			}
			if !slices.Equal(saved, a) {
				t.Fatal("mutated input")
			}
		}
	}
}
func TestLogMomentAccuracy(t *testing.T) {
	// All possible integer-weighted luminances of an RGB8 source.
	for n := 0; n <= 255000; n++ {
		x := 32 + float64(n)/1000
		if math.Abs(sceneLogPixel(x)-math.Log(x)) > 2e-15 {
			t.Fatal(x)
		}
	}
	a := []float64{0., 1., 2., 242., 72., 14., 255., 255., 255.}
	out := studioLogMoments(a, 3, 1, 32).arr()
	for j := 0; j < len(a); j += 3 {
		m := math.Log(32 + .299*a[j] + .587*a[j+1] + .114*a[j+2])
		if math.Abs(m-out[j]) > 2e-15 || out[j+1] != out[j]*out[j] || out[j+2] != 1 {
			t.Fatal(j)
		}
	}
}
func TestBandBoundaries(t *testing.T) {
	a := make([]float64, 19*12*3)
	for j := 0; j < len(a); j += 3 {
		if j%5 != 0 {
			v := float64(j%9+1) / 3
			a[j], a[j+1], a[j+2] = 4*v, 16*v, v
		}
	}
	out := studioBand(a, 19, 12, .6, 3.5, 2, .12).arr()
	for j := 0; j < len(out); j += 3 {
		if math.Abs(out[j]) > 1e-14 || out[j+2] > 1 || out[j+2] < 0 || (a[j+2] == 0 && out[j+2] != 0) {
			t.Fatal(j)
		}
	}
	for _, call := range []func(){
		func() { studioLogMoments(a, 19, 12, math.NaN()) },
		func() { studioLogMoments([]float64{-1, 255, 0}, 1, 1, 32) },
		func() { studioPlane(a, 19, 12, 2) },
		func() { studioPlane(a, 19, 36, 0) },
		func() { studioBand(a, 19, 12, 3, 3, 2, .12) },
		func() { studioBand(a, 19, 12, .6, 3.5, math.Inf(1), .12) },
		func() { studioBand([]float64{1, 0, -1}, 1, 1, .6, 3.5, 2, .12) },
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
func BenchmarkBand(b *testing.B) {
	a := make([]float64, 512*512*3)
	for i := range a {
		a[i] = 1 + float64(i%13)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		studioBand(a, 512, 512, .6, 3.5, 2, .12)
	}
}
