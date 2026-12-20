package main

import (
	"math"
	"slices"
	"testing"
)

func TestDomeFront(t *testing.T) {
	p := []float64{0, 0, .4, -.3, -.4, .3, .8, 0, 2, 0}
	c := slices.Clone(p)
	a := []float64{0, 0, 1}
	r := studioDome(p, a, a, .25, 1).arr()
	if !slices.Equal(p, c) || !slices.Equal(r[:6], []float64{0, 0, 0, 0, 1, 1}) {
		t.Fatal("mutated input or incorrect apex")
	}
	for i, v := range []float64{.4, -.3, .4, -.3, math.Sqrt(.75), math.Sqrt(.75)} {
		if math.Abs(r[6+i]-v) > 1e-14 {
			t.Fatal(r)
		}
	}
	if !slices.Equal(r[18:], make([]float64, 12)) {
		t.Fatal("outside cap", r)
	}
	s := studioDome(p, a, a, .25, 1.34).arr()
	if !(0 < s[6] && s[6] < .4 && s[6] == -s[12] && s[7] == -s[13]) {
		t.Fatal(s)
	}
}

func TestDomeTilt(t *testing.T) {
	// Without refraction the base hit is simply the intersection of
	// a straight line with the plane; independent of the cap curvature.
	a, v := []float64{.6, 0, .8}, []float64{0, .28, .96}
	xy := []float64{-.07, .03, .16, -.25, .17, .09}
	out := studioDome(xy, a, v, .31, 1).arr()
	for j := 0; j < len(xy); j += 2 {
		scale := (.6*xy[j] + .31) / (.8 * .96)
		x := .8*xy[j] + .6*.96*scale
		y := xy[j+1] - .28*scale
		if math.Abs(out[3*j]-x) > 2e-14 || math.Abs(out[3*j+1]-y) > 2e-14 || out[3*j+5] <= 0 {
			t.Fatal(out)
		}
	}
}

func TestDomeReject(t *testing.T) {
	a := []float64{0, 0, 1}
	p := []float64{.1, 0}
	for _, call := range []func(){
		func() { studioDome(nil, a, a, .3, 1.1) },
		func() { studioDome(p[:1], a, a, .3, 1.1) },
		func() { studioDome(make([]float64, 349526), a, a, .3, 1.1) },
		func() { studioDome(p, p, a, .3, 1.1) },
		func() { studioDome(p, a, []float64{0, 0, 1.2}, .3, 1.1) },
		func() { studioDome(p, []float64{.8, 0, .6}, []float64{-.8, 0, .6}, .3, 1.1) },
		func() { studioDome(p, a, a, math.NaN(), 1.1) },
		func() { studioDome(p, a, a, .5, .9) },
		func() { studioDome(p, a, a, .5, math.Inf(1)) },
		func() { studioDome([]float64{0, math.NaN()}, a, a, .3, 1.1) },
		func() { studioDome(p, a, []float64{math.NaN(), 0, 1}, .3, 1.1) },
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

func BenchmarkDome(b *testing.B) {
	p := make([]float64, 2*64*32)
	for i := 0; i < len(p)/2; i++ {
		p[2*i] = float64((i%64)-32) / 32
		p[2*i+1] = float64((i/64)-16) / 32
	}
	a, v := []float64{0, 0, 1}, []float64{-.6, 0, .8}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		studioDome(p, a, v, .36, 1.34)
	}
}
