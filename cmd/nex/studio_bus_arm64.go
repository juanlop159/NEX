//go:build arm64 && !purego

package main

//go:noescape
func addStereo4(dst, src *float64, blocks int, gain *[2]float64)

func addStereo(dst, src []float64, left, right float64) {
	n := min(len(src), len(dst)) &^ 7
	if n != 0 {
		addStereo4(&dst[0], &src[0], n/8, &[2]float64{left, right})
	}
	addStereoScalar(dst[n:], src[n:], left, right)
}
