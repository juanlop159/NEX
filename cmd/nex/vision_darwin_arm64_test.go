//go:build nexvision && cgo && darwin && arm64

package main

import ("runtime";"testing")

// Regression for intermittent row corruption under Go GC on an M4.
// Exact dyadic data makes the scalar result independent of reduction order.
// Use the actual CLIP projection shape and avoid any checkpoint or file IO.
func TestVisionProjectionDuringGC(t *testing.T) {
	const m, n, k = 77, 768, 768
	x, w := vseq(m*k).A, vseq(n*k).A
	want, got := make([]float64, m*n), make([]float64, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			for z := 0; z < k; z++ {
				want[i*n+j] += x[i*k+z] * w[j*k+z]
			}
		}
	}
	done, exited := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(exited)
		for {
			select {
			case <-done:
				return
			default:
				runtime.GC()
			}
		}
	}()
	defer func() { close(done); <-exited }()
	for rep := 0; rep < 1024; rep++ {
		visMM(m, n, k, x, k, w, k, got, n, true)
		for i, z := range got {
			if z != want[i] {
				t.Fatalf("iteration %d row %d column %d got %g want %g", rep, i/n, i%n, z, want[i])
			}
		}
	}
}
