package main

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
)

func TestRasterSharedEdgeDepthAndTies(t *testing.T) {
	square := []float64{0, 0, -5, 0, 4, 0, -5, 8, 4, 4, -5, 12, 0, 4, -5, 4}
	for _, idx := range [][]float64{{0, 1, 2, 2, 3, 0}, {2, 1, 0, 2, 0, 3}} {
		out := studioRaster(4, 4, square, 4, idx).arr()
		for y := 0; y < 4; y++ {
			for x := 0; x < 4; x++ {
				start := (4*y + x) * 3
				winner := 1.
				if x < y {
					winner = 2
				}
				if out[start] != winner || out[start+1] != -5 || out[start+2] != float64(x*2+y)+1.5 {
					t.Fatalf("pixel %d,%d = %v", x, y, out[start:start+3])
				}
			}
		}
	}
	overlap := append(square, -15, -15, 0, 1, 40, 0, 0, 1, 0, 40, 0, 1)
	out := studioRaster(5, 4, overlap, 4, []float64{0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 5, 3, 3, 3}).arr()
	for i := 0; i < 20; i++ {
		if out[i*3] != 3 || out[i*3+1] != 0 || out[i*3+2] != 1 {
			t.Fatal("near surface or tie lost")
		}
	}
}

func TestRasterDifferential(t *testing.T) {
	// Solve each independent triangle in floating point at every pixel.
	// Integer grid corners make all edge zeros exact. Use the centroid
	// of strict interiors only, with boundary pixels covered above.
	rng := rand.New(rand.NewSource(421))
	for rep := 0; rep < 50; rep++ {
		var v, idx []float64
		for i := 0; i < 42; i++ {
			v = append(v, float64(rng.Intn(52)-14), float64(rng.Intn(37)-10), rng.NormFloat64(), rng.NormFloat64())
			idx = append(idx, float64(i))
		}
		out := studioRaster(22, 17, v, 4, idx).arr()
		for k := 0; k < 22*17; k++ {
			x, y := float64(k%22)+.5, float64(k/22)+.5
			var win, z, h float64
			edge := false
			for j := 0; j < len(v); j += 12 {
				a, b, c := v[j:], v[j+4:], v[j+8:]
				dx, dy := x-a[0], y-a[1]
				det := (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
				if det == 0 {
					continue
				}
				u := (dx*(c[1]-a[1]) - dy*(c[0]-a[0])) / det
				w := (dy*(b[0]-a[0]) - dx*(b[1]-a[1])) / det
				r := 1 - u - w
				if math.Abs(u) < 1e-13 || math.Abs(r) < 1e-13 || math.Abs(w) < 1e-13 {
					edge = true
				}
				if u < 0 || w < 0 || r < 0 {
					continue
				}
				d := r*a[2] + u*b[2] + w*c[2]
				if win == 0 || d > z {
					win, z, h = float64(j/12+1), d, r*a[3]+u*b[3]+w*c[3]
				}
			}
			if !edge && (out[k*3] != win || math.Abs(out[k*3+1]-z) > 1e-12 || math.Abs(out[k*3+2]-h) > 1e-12) {
				t.Fatalf("iteration %d sample %d", rep, k)
			}
		}
	}
}

func TestRasterRange(t *testing.T) {
	v := []float64{0, 0, 1, 1, 0, 1, 0, 1, 1}
	for _, f := range []func(){
		func() { studioRaster(0, 1, v, 3, nil) }, func() { studioRaster(9999, 1, v, 3, nil) },
		func() { studioRaster(4096, 4096, v, 3, nil) }, func() { studioRaster(4, 4, v, 0, nil) },
		func() { studioRaster(4, 4, v, 4, nil) }, func() { studioRaster(4, 4, v, 3, []float64{0, 1}) },
		func() { studioRaster(4, 4, v, 3, []float64{0, 1, -1}) }, func() { studioRaster(4, 4, v, 3, []float64{0, 1, 3}) },
		func() { studioRaster(4, 4, v, 3, []float64{0, 1, .1}) }, func() { studioRaster(4, 4, v, 3, []float64{0, 1, math.NaN()}) },
		func() { studioRaster(1, 1, []float64{0, 1, math.Inf(1)}, 3, nil) },
		func() { studioRaster(1, 1, []float64{math.NaN(), 1, 1}, 3, nil) },
		func() { studioRaster(1, 1, []float64{1, 100001, 1}, 3, nil) },
		func() { packFloat32([]float64{math.NaN()}) }, func() { packFloat32([]float64{1e60}) },
	} {
		func() {
			defer func() {
				if _, ok := recover().(string); !ok {
					t.Fatal("expected validation error")
				}
			}()
			f()
		}()
	}
	data := []float64{0, math.Copysign(0, -1), math.SmallestNonzeroFloat32, math.MaxFloat32, math.Pi, -.125}
	raw := packFloat32(data).str()
	for i, x := range data {
		if binary.LittleEndian.Uint32([]byte(raw)[4*i:]) != math.Float32bits(float32(x)) {
			t.Fatal("binary conversion")
		}
	}
}
