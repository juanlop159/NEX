package main

import (
	"math"
	"testing"
)

func TestSurfaceSampling(t *testing.T) {
	base := []float64{-2, 3, 8}
	tex := []float64{1, -2, 4, 3, 0, 6, 5, 2, 8, 7, 4, 10}
	for _, tc := range []struct {
		u, v, a float64
		want    []float64
	}{
		{0.5, 0.5, 1, tex[:3]}, {2, 2, 1, tex[9:]}, {1, 1, .5, []float64{1, 2, 7.5}},
		{1, 1, 0, base}, {-.01, 1, 1, base}, {1, 2.1, 1, base},
	} {
		got := studioSurface(base, 1, 1, tex, 2, 2, []float64{tc.u, tc.v, tc.a}).arr()
		for i, v := range got {
			if v != tc.want[i] {
				t.Fatalf("%v got %v", tc, got)
			}
		}
		got[0] = 100
		if base[0] != -2 || tex[0] != 1 {
			t.Fatal("modified input")
		}
	}
}

func TestSurfaceAnisotropy(t *testing.T) {
	// One axis is undersampled by 4x. The orthogonal stripe must stay sharp.
	var tex, chart []float64
	for y := 0; y < 2; y++ {
		for x := 0; x < 16; x++ {
			tex = append(tex, float64(x%2), float64(y), -1)
		}
		for x := 0; x < 4; x++ {
			chart = append(chart, float64(4*x)+2.5, float64(y)+.5, 1)
		}
	}
	got := studioSurface(make([]float64, 24), 4, 2, tex, 16, 2, chart).arr()
	for i := 0; i < 8; i++ {
		// End sample falls beyond texel 15. Its last tap clamps to white.
		want := 1 - math.Sqrt(15)/8
		if i%4 == 3 {
			want += (3*math.Sqrt(15)/8 - 1) / 4
		}
		if math.Abs(got[3*i]-want) > 1e-12 || got[3*i+1] != float64(i/4) || got[3*i+2] != -1 {
			t.Fatalf("unexpected stripe %v", got)
		}
	}
	chart[5] = 0
	if studioSurface(make([]float64, 24), 4, 2, tex, 16, 2, chart).arr()[0] != 0 {
		t.Fatal("crossed a gap in coverage")
	}
}

func TestSurfaceInvalid(t *testing.T) {
	v := []float64{0, 0, 0}
	for _, call := range []func(){
		func() { studioSurface(v, 0, 1, v, 1, 1, v) },
		func() { studioSurface(v, 1, 1, v, 2, 1, v) },
		func() { studioSurface(v, 1, 1, v, 1, 1, v[:2]) },
		func() { studioSurface(v, 1, 1, v, 1, 1, []float64{1, 1, -.01}) },
		func() { studioSurface(v, 1, 1, v, 1, 1, []float64{1, 1, 1.01}) },
		func() { studioSurface(v, 1, 1, v, 1, 1, []float64{math.NaN(), 0, 0}) },
		func() { studioSurface(v, 1, 1, []float64{0, math.Inf(1), 0}, 1, 1, v) },
	} {
		func() {
			defer func() {
				if _, ok := recover().(string); !ok {
					t.Fatal("expected surface validation error")
				}
			}()
			call()
		}()
	}
}

func BenchmarkSurface(b *testing.B) {
	base := make([]float64, 3*256*256)
	tex := make([]float64, 3*512*512)
	grid := make([]float64, len(base))
	for i := 0; i < len(grid)/3; i++ {
		grid[3*i], grid[3*i+1], grid[3*i+2] = float64(i%256)*1.8, float64(i/256)*1.1, 1
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		studioSurface(base, 256, 256, tex, 512, 512, grid)
	}
}
