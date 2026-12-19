//go:build !arm64 || purego

package main

func addStereo(dst, src []float64, left, right float64) {
	addStereoScalar(dst, src, left, right)
}
