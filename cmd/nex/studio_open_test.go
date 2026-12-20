package main

import (
	"math"
	"math/rand"
	"slices"
	"testing"
)

func TestGrayscaleOpening(t *testing.T) {
	r := rand.New(rand.NewSource(7901))
	for w := 1; w <= 10; w++ {
		for h := 1; h <= 9; h++ {
			buf := make([]float64, w*h)
			for i := range buf {
				buf[i] = float64(r.Intn(7) - 3)
			}
			for rx := 0; rx <= w; rx++ {
				for ry := 0; ry <= h; ry++ {
					want := slices.Clone(buf)
					for _, low := range []bool{true, false} {
						row := slices.Clone(want)
						for p := range want {
							for q, v := range row {
								dx, dy := q%w-p%w, q/w-p/w
								if dx < -rx || dx > rx || dy < -ry || dy > ry {
									continue
								}
								if low {
									want[p] = min(want[p], v)
								} else {
									want[p] = max(want[p], v)
								}
							}
						}
					}
					src := slices.Clone(buf)
					got := studioOpen(src, w, h, rx, ry).arr()
					again := studioOpen(got, w, h, rx, ry).arr()
					if !slices.Equal(want, got) || !slices.Equal(src, buf) || !slices.Equal(again, got) {
						t.Fatalf("opening mismatch %dx%d radius %dx%d", w, h, rx, ry)
					}
				}
			}
		}
	}
}

func TestGrayscaleOpeningReject(t *testing.T) {
	for _, test := range []struct {
		v float64
		r int
	}{{0, -1}, {0, 2}, {math.NaN(), 1}, {math.Inf(1), 0}} {
		func() {
			defer func() {
				if _, ok := recover().(string); !ok {
					t.Fatal("expected invalid opening")
				}
			}()
			studioOpen([]float64{test.v}, 1, 1, 1, test.r)
		}()
	}
}

func BenchmarkOpening(b *testing.B) {
	src := make([]float64, 704*396)
	for i := range src {
		src[i] = math.Sin(float64(i))
	}
	b.ReportAllocs()
	b.ResetTimer()
	for n := 0; n < b.N; n++ {
		studioOpen(src, 704, 396, 6, 6)
	}
}
