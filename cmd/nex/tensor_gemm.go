package main

import "math"

// Compatibility reference for the native two-lane kernel. Do not reassociate
// or fuse the product and sum: the scalar oracle uses two roundings.
func tensorGemm(args []Val) Val {
	if args[0].K != 1 || args[1].K != 1 {
		fail("tensor_gemm: expected arrays")
	}
	dim := func(v Val) int {
		if v.K != 0 || !(v.N >= 1 && v.N <= 1048576 && v.N == math.Trunc(v.N)) {
			fail("tensor_gemm: invalid dimensions")
		}
		return int(v.N)
	}
	m, k, n := dim(args[2]), dim(args[3]), dim(args[4])
	a, b := args[0].A, args[1].A
	if int64(m)*int64(k) > 1048576 || int64(k)*int64(n) > 1048576 ||
		int64(m)*int64(n) > 1048576 || int64(m)*int64(k)*int64(n) > 50000000 ||
		len(a) != m*k || len(b) != k*n {
		fail("tensor_gemm: shape or work limit")
	}
	for _, input := range [][]float64{a, b} {
		for _, x := range input {
			if !(math.Abs(x) <= 1e100) {
				fail("tensor_gemm: nonfinite or unbounded input")
			}
		}
	}
	out := make([]float64, m*n)
	for i := 0; i < m; i++ {
		for t := 0; t < k; t++ {
			av := a[i*k+t]
			for j := 0; j < n; j++ {
				product := float64(av * b[t*n+j])
				out[i*n+j] += product
			}
		}
	}
	return Val{K: 1, A: out}
}
