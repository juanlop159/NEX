//go:build nexscene

package main

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"testing"
)

// Collected independently from Go 1.23.12 math.Sin, math.Cos, math.Exp
// on Darwin/arm64. Require every bit including the sign of zero.
func TestSceneMathTrace(t *testing.T) {
	h := sha256.New()
	for i := -32768; i < 32768; i++ {
		x := float64(i) / 53
		for _, f := range []func(float64) float64{sceneSin, sceneCos, sceneExp} {
			binary.Write(h, binary.LittleEndian, math.Float64bits(f(x)))
		}
	}
	if got := fmt.Sprintf("%x", h.Sum(nil)); got != "a60da8bb6faec0ae9e5db4f6c67915381b676707cd97c86eb91e406d5e201322" {
		t.Fatalf("scene scalar drift %s", got)
	}
}

func TestSceneSpecialCases(t *testing.T) {
	for _, x := range []float64{0, math.Copysign(0, -1), 1 << 21, -1 << 21, math.Inf(-1), math.Inf(1), math.NaN()} {
		for _, pair := range [][2]func(float64) float64{{sceneSin, math.Sin}, {sceneCos, math.Cos}, {sceneExp, math.Exp}} {
			got, want := pair[0](x), pair[1](x)
			if math.Float64bits(got) != math.Float64bits(want) && !(math.IsNaN(got) && math.IsNaN(want)) {
				t.Fatalf("x=%g got %g want %g", x, got, want)
			}
		}
	}
}
