package main

import "math"

// Mutates only the separate output array, after all validation succeeds.
// NEX numeric arrays have no view/slice operation: equal starting addresses
// identify aliases. The host compatibility path preserves scalar ordering.
func tensorTile(args []Val) Val {
	for i := 0; i < 3; i++ {
		if args[i].K != 1 {
			fail("tensor_tile: expected arrays")
		}
	}
	x, w, out := args[0].A, args[1].A, args[2].A
	if len(out) > 0 && ((len(x) > 0 && &out[0] == &x[0]) || (len(w) > 0 && &out[0] == &w[0])) {
		fail("tensor_tile: aliased output")
	}
	dim := func(v Val, min float64) int64 {
		if v.K != 0 || !(v.N >= min && v.N <= 1048576 && v.N == math.Trunc(v.N)) {
			fail("tensor_tile: invalid dimensions")
		}
		return int64(v.N)
	}
	m, k, n := dim(args[3],1), dim(args[4],1), dim(args[5],1)
	first, count := dim(args[6],0), dim(args[7],1)
	if first > k {
		fail("tensor_tile: invalid dimensions")
	}
	if count > k-first || m*k > 1048576 || count*n > 1048576 || m*n > 1048576 ||
		m*k*n > 50000000 || int64(len(x)) != m*k || int64(len(w)) != count*n || int64(len(out)) != m*n {
		fail("tensor_tile: shape or work limit")
	}
	for _, a := range [][]float64{x,w} {
		for _, v := range a {
			if !(math.Abs(v) <= 1e100) {
				fail("tensor_tile: nonfinite or unbounded input")
			}
		}
	}
	for _, v := range out {
		if !(math.Abs(v) <= 1e210) {
			fail("tensor_tile: invalid accumulator")
		}
	}
	for i := int64(0); i < m; i++ {
		for t := int64(0); t < count; t++ {
			a := x[i*k+first+t]
			for j := int64(0); j < n; j++ {
				product := float64(a*w[t*n+j])
				out[i*n+j] += product
			}
		}
	}
	return number(0)
}
