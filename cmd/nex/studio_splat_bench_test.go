package main

import (
	"math"
	"testing"
)

// Cover both aligned and sheared charts. The latter cannot skip rotation
// and uses partial coverage, as in the rotating face material.
func BenchmarkSurfaceTransfer(b *testing.B) {
	samples := make([]float64, 3*256*256)
	texture := make([]float64, 3*512*512)
	field := make([]float64, len(samples))
	for i := range texture {
		texture[i] = math.Sin(float64(i) * .21)
	}
	for _, name := range []string{"aligned", "sheared"} {
		for i := 0; i < len(samples)/3; i++ {
			x, y := float64(i%256), float64(i/256)
			u, v, a := 1.8*x, 1.1*y, 1.
			if name == "sheared" {
				u, v = 1.8*x+.19*y, .36*x+.84*y
				a = math.Max(0, math.Sin(.012*x)+.1*math.Cos(.1*y)-.15)
			}
			field[3*i], field[3*i+1], field[3*i+2] = u, v, a
			samples[3*i], samples[3*i+1], samples[3*i+2] = math.Cos(x), math.Sin(y), 1
		}
		b.Run(name+"/gather", func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				studioSurface(samples, 256, 256, texture, 512, 512, field)
			}
		})
		b.Run(name+"/splat", func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				studioSplat(samples, 256, 256, 512, 512, field)
			}
		})
	}
}
