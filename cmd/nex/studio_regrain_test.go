package main

import (
	"math"
	"slices"
	"testing"
)

func TestRegrainDirect2D(t *testing.T) {
	// A bilinear polynomial is reproduced exactly on the clamped texel
	// centres. The half-step chart magnifies it, so no footprint averaging
	// is needed. Neither the sampler nor the plane filter is used as oracle.
	material := func(x, y float64) [3]float64 {
		return [3]float64{93.25 + 13*x*y, 69.5 + 17*x, 170.75 - 29*y}
	}
	const w, h, tw, th = 7, 5, 3, 2
	var base, tex, field []float64
	for k := 0; k < tw*th; k++ {
		v := material(float64(k%tw), float64(k/tw))
		tex = append(tex, v[:]...)
	}
	var residual, weight [w * h]float64
	for k := range weight {
		u, v := .5*float64(k%w), .5*float64(k/w)
		a := float64((k+3)%7) / 6
		if k == w {
			u = -.125
		}
		if k == w*h-2 {
			v = th + .125
		}
		field = append(field, u, v, a)
		r, g, b := 77.5+float64(k), 95.25+float64(k%5), 123.75-float64(k%9)
		base = append(base, r, g, b)
		if u >= 0 && u <= tw && v >= 0 && v <= th {
			s := material(max(0, min(tw-1, u-.5)), max(0, min(th-1, v-.5)))
			residual[k] = a * (299*(s[0]-r) + 587*(s[1]-g) + 114*(s[2]-b)) / 1000
			weight[k] = a
		}
	}
	fold := func(i, n int) int {
		for i < 0 || i >= n {
			if i < 0 {
				i = -i
			} else {
				i = 2*n - 2 - i
			}
		}
		return i
	}
	savedBase, savedTex, savedField := slices.Clone(base), slices.Clone(tex), slices.Clone(field)
	for _, sigma := range []float64{.125, .8125, 1.25, 2.3} {
		got := studioRegrain(base, w, h, tex, tw, th, field, sigma).arr()
		if len(got) != len(base) {
			t.Fatalf("got %d channels, want %d", len(got), len(base))
		}
		radius := int(math.RoundToEven(8*sigma+1)) / 2
		for k, a := range weight {
			sum, mass := 0., 0.
			for dy := -radius; dy <= radius; dy++ {
				for dx := -radius; dx <= radius; dx++ {
					j := fold(k/w+dy, h)*w + fold(k%w+dx, w)
					g := math.Exp(-float64(dx*dx+dy*dy) / (2 * sigma * sigma))
					sum += g * residual[j]
					mass += g * weight[j]
				}
			}
			for i := k * 3; i < k*3+3; i++ {
				want := base[i] + residual[k] - a*sum/mass
				if !(math.Abs(got[i]-want) < 1e-11) || (a == 0 && got[i] != base[i]) {
					t.Fatalf("sigma %g channel %d got %.16g want %.16g", sigma, i, got[i], want)
				}
			}
		}
		got[0] = -1
		if !slices.Equal(base, savedBase) || !slices.Equal(tex, savedTex) || !slices.Equal(field, savedField) {
			t.Fatal("mutated or aliased an input")
		}
	}
}

func TestRegrainConstantExposure(t *testing.T) {
	// A uniform colour offset cancels even at a soft boundary, including
	// when every positive weight is far below a typical epsilon cutoff.
	var base, field []float64
	for _, a := range []float64{1, 0, .125, .75, .25} {
		base = append(base, 7.25, 88.75, 134.5)
		field = append(field, .5, .5, a)
	}
	tex := []float64{255, 133, 6}
	for pass := 0; pass < 2; pass++ {
		got := studioRegrain(base, 1, 5, tex, 1, 1, field, 32).arr()
		for i, v := range got {
			if !(math.Abs(v-base[i]) < 1e-11) {
				t.Fatalf("constant exposure leaked at %d: %g", i, v-base[i])
			}
		}
		for i := 2; i < len(field); i += 3 {
			field[i] *= 1e-8
		}
	}
}

func TestRegrainInvisibleNeighbours(t *testing.T) {
	base := []float64{80, 80, 80, 0, 0, 0, 120, 120, 120}
	tex := []float64{190, 190, 190}
	field := []float64{.5, .5, 1, .5, .5, 0, .5, .5, 1}
	visible := studioRegrain(base, 3, 1, tex, 1, 1, field, 1.5).arr()
	if !(visible[0] > 80 && visible[6] < 120) {
		t.Fatal("missing detail", visible)
	}
	for _, hole := range [][3]float64{{.5, .5, 0}, {-.01, .5, 1}, {.5, 1.01, 1}} {
		copy(field[3:6], hole[:])
		base[3], base[4], base[5] = 217, 255, 11
		got := studioRegrain(base, 3, 1, tex, 1, 1, field, 1.5).arr()
		if !slices.Equal(got[:3], visible[:3]) || !slices.Equal(got[6:], visible[6:]) || !slices.Equal(got[3:6], base[3:6]) {
			t.Fatalf("hole %v changed the image: %v", hole, got)
		}
	}
}

func TestRegrainHeadroom(t *testing.T) {
	base := []float64{254.75, 10.5, 33.75, 128.75, 128.5, .5}
	tex := []float64{255, 255, 255, 0, 0, 0}
	field := []float64{.5, .5, 1, 1.5, .5, 1}
	got := studioRegrain(base, 2, 1, tex, 2, 1, field, 1).arr()
	want := []float64{255, 10.75, 34, 128.25, 128, 0}
	if !slices.Equal(got, want) {
		t.Fatalf("shared RGB limit: got %v want %v", got, want)
	}
}

func TestRegrainReject(t *testing.T) {
	v := []float64{1, 1, 1}
	reject := func(base []float64, w, h int, tex []float64, tw, th int, field []float64, sigma float64) {
		t.Helper()
		defer func() {
			if _, ok := recover().(string); !ok {
				t.Fatalf("expected validation error for %dx%d, texture %dx%d, chart %v, sigma %g", w, h, tw, th, field[:min(3, len(field))], sigma)
			}
		}()
		studioRegrain(base, w, h, tex, tw, th, field, sigma)
	}
	for _, sigma := range []float64{.12499, 32.001, math.NaN(), math.Inf(1)} {
		reject(v, 1, 1, v, 1, 1, v, sigma)
	}
	for _, x := range []float64{-.001, 255.001, math.NaN(), math.Inf(-1)} {
		reject([]float64{0, x, 0}, 1, 1, v, 1, 1, v, 1)
		reject(v, 1, 1, []float64{0, 0, x}, 1, 1, v, 1)
	}
	for _, bad := range [][]float64{v[:2], {0, 0, -.1}, {1, 1, 1.01}, {0, 0, math.NaN()}, {math.NaN(), 0, 0}, {0, 1e6 + 1, 0}} {
		reject(v, 1, 1, v, 1, 1, bad, 1)
	}
	reject(nil, 0, 1, v, 1, 1, nil, 1)
	reject(v, 1, 1, nil, 1, 0, v, 1)
	reject(v[:2], 1, 1, v, 1, 1, v, 1)
	reject(v, 1, 1, v[:2], 1, 1, v, 1)
	large := make([]float64, 3*1024*342)
	reject(large, 1024, 342, v, 1, 1, large, 1)
	reject(v, 1, 1, large, 1024, 342, v, 1)
}

func BenchmarkRegrain(b *testing.B) {
	base := make([]float64, 3*256*256)
	tex := make([]float64, 3*512*512)
	field := make([]float64, len(base))
	for i := range tex {
		tex[i] = float64(i % 251)
	}
	for i := range base {
		base[i] = 96 + float64(i%53)
	}
	for k := 0; k < 256*256; k++ {
		x, y := float64(k%256), float64(k/256)
		field[3*k], field[3*k+1], field[3*k+2] = 1.8*x+.17*y, .2*x+1.4*y, .75
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		studioRegrain(base, 256, 256, tex, 512, 512, field, 2)
	}
}

func TestRegrainOutsideFootprint(t *testing.T) {
	base := []float64{100, 100, 100, 100, 100, 100, 100, 100, 100}
	tex := []float64{0, 0, 0, 255, 255, 255, 0, 0, 0}
	uv := []float64{.5, .5, 1, 100, .5, 1, 1.5, .5, 1}
	ignore := slices.Clone(uv)
	ignore[5] = 0
	want := studioRegrain(base, 3, 1, tex, 3, 1, ignore, 1.5).arr()
	got := studioRegrain(base, 3, 1, tex, 3, 1, uv, 1.5).arr()
	if !slices.Equal(got, want) || uv[5] != 1 {
		t.Fatalf("invisible projection changed adjacent detail: %v, want %v", got, want)
	}
}
