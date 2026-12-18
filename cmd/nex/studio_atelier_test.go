package main

import (
	"math"
	"strings"
	"testing"
)

func TestAtelierRegistration(t *testing.T) {
	// Orthographic analytic box covers exactly half the sensor on each axis.
	box := arrVal([]float64{1, 0, 0, 0, .5, .5, .1, 0, 0, 0xff0000, 0})
	img := atelierImage([]Val{box}, 64, 64, []float64{0, 1, 0, 0, 2, 7}).arr()
	for i := 0; i < 64*64; i++ {
		x, y := i%64, i/64
		inside := x >= 16 && x < 48 && y >= 16 && y < 48
		if (img[3*i+1] == 1) != inside {
			t.Fatalf("coverage at %d,%d", x, y)
		}
	}
}
func TestAtelierInvalid(t *testing.T) {
	for _, row := range [][]float64{{}, {1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0}, {7, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0}, {1, 0, 0, 0, 1, 1, 1, 0, 0, math.Inf(1), 0}} {
		func() {
			defer func() {
				msg, ok := recover().(string)
				if !ok || !strings.HasPrefix(msg, "atelier:") {
					t.Fatalf("invalid shape accepted or unexpected error %q", msg)
				}
			}()
			atPartFrom(row)
		}()
	}
}
func TestAtelierPose(t *testing.T) {
	p := atPartFrom([]float64{0, 0, 0, 0, 1, 1, 1, 51, -23, 0, 0})
	q := scVec{.1, -.7, 1.5}
	err := p.axes.project(p.axes.unproject(q)).sub(q)
	if err.dot(err) > 1e-24 {
		t.Fatal("inconsistent forward/inverse pose")
	}
}
