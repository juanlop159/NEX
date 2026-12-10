package main

import "math"

// Bounded contiguous output positions; no halo copies or redundant convolution.
func tensorConvRows(args []Val) Val {
	for i := 0; i < 3; i++ {
		if args[i].K != 1 {
			fail("tensor_crows: expected arrays")
		}
	}
	dim := func(v Val) int64 {
		if v.K != 0 || !(v.N >= 1 && v.N <= 1048576 && v.N == math.Trunc(v.N)) {
			fail("tensor_crows: invalid dimensions")
		}
		return int64(v.N)
	}
	h, w, ci, co := dim(args[3]), dim(args[4]), dim(args[5]), dim(args[6])
	count := dim(args[8])
	f := args[7]
	if f.K != 0 || !(f.N >= 0 && f.N <= float64(h*w) && f.N == math.Trunc(f.N)) {
		fail("tensor_crows: invalid dimensions")
	}
	first := int64(f.N)
	if count > h*w-first { fail("tensor_crows: invalid dimensions") }
	x, weights, bias := args[0].A, args[1].A, args[2].A
	if h*w*ci > 1048576 || count*co > 1048576 || co*9*ci > 1048576 ||
		int64(len(x)) != h*w*ci || int64(len(weights)) != co*9*ci || int64(len(bias)) != co {
		fail("tensor_crows: shape or work limit")
	}
	if count*co*9*ci > 50000000 {
		fail("tensor_crows: shape or work limit")
	}
	for _, a := range [][]float64{x, weights, bias} {
		for _, v := range a {
			if !(math.Abs(v) <= 1e100) {
				fail("tensor_crows: nonfinite or unbounded input")
			}
		}
	}
	out := make([]float64, count*co)
	for row := int64(0); row < count; row++ {
		y, xx := (first+row)/w, (first+row)%w
		for c := int64(0); c < co; c++ {
				sum := bias[c]
				for ky := int64(0); ky < 3; ky++ {
					for kx := int64(0); kx < 3; kx++ {
						iy, ix := y+ky-1, xx+kx-1
						if iy >= 0 && iy < h && ix >= 0 && ix < w {
							ia, ib := (iy*w+ix)*ci, (c*9+ky*3+kx)*ci
							// Slice once; the contiguous loop can eliminate per-element bounds checks.
							xs, ws := x[ia:ia+ci], weights[ib:ib+ci]
							for j, v := range xs {
								product := float64(v * ws[j])
								sum += product
							}
						}
					}
				}
			out[row*co+c] = sum
		}
	}
	return Val{K: 1, A: out}
}
