package main

import "math"

// Gather caller-selected positions, validating input and weights once.
func tensorConvSelected(args []Val) Val {
	for i := 0; i < 3; i++ {
		if args[i].K != 1 {
			fail("tensor_csel: expected arrays")
		}
	}
	dim := func(v Val) int64 {
		if v.K != 0 || !(v.N >= 1 && v.N <= 1048576 && v.N == math.Trunc(v.N)) {
			fail("tensor_csel: invalid dimensions")
		}
		return int64(v.N)
	}
	h, w, ci, co := dim(args[3]), dim(args[4]), dim(args[5]), dim(args[6])
	if args[7].K != 1 { fail("tensor_csel: expected arrays") }
	pos := args[7].A
	count := int64(len(pos))
	if count < 1 || count > 1048576 { fail("tensor_csel: invalid dimensions") }
	x, weights, bias := args[0].A, args[1].A, args[2].A
	if h*w*ci > 1048576 || count*co > 1048576 || co*9*ci > 1048576 ||
		int64(len(x)) != h*w*ci || int64(len(weights)) != co*9*ci || int64(len(bias)) != co {
		fail("tensor_csel: shape or work limit")
	}
	if count*co*9*ci > 50000000 {
		fail("tensor_csel: shape or work limit")
	}
	for _, p := range pos {
		if !(p >= 0 && p < float64(h*w) && p == math.Trunc(p)) { fail("tensor_csel: invalid position") }
	}
	for _, a := range [][]float64{x, weights, bias} {
		for _, v := range a {
			if !(math.Abs(v) <= 1e100) {
				fail("tensor_csel: nonfinite or unbounded input")
			}
		}
	}
	out := make([]float64, count*co)
	for row := int64(0); row < count; row++ {
		spatial := int64(pos[row])
		y, xx := spatial/w, spatial%w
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
