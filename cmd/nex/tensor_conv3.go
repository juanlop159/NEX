package main

import "math"

// Scalar host compatibility for native HWC/OHWI 3x3 convolution.
func tensorConv3(args []Val) Val {
	for i := 0; i < 3; i++ {
		if args[i].K != 1 {
			fail("tensor_conv3: expected arrays")
		}
	}
	dim := func(v Val) int64 {
		if v.K != 0 || !(v.N >= 1 && v.N <= 1048576 && v.N == math.Trunc(v.N)) {
			fail("tensor_conv3: invalid dimensions")
		}
		return int64(v.N)
	}
	h, w, ci, co := dim(args[3]), dim(args[4]), dim(args[5]), dim(args[6])
	x, weights, bias := args[0].A, args[1].A, args[2].A
	if h*w*ci > 1048576 || h*w*co > 1048576 || co*9*ci > 1048576 ||
		int64(len(x)) != h*w*ci || int64(len(weights)) != co*9*ci || int64(len(bias)) != co {
		fail("tensor_conv3: shape or work limit")
	}
	if h*w*co*9*ci > 50000000 {
		fail("tensor_conv3: shape or work limit")
	}
	for _, a := range [][]float64{x, weights, bias} {
		for _, v := range a {
			if !(math.Abs(v) <= 1e100) {
				fail("tensor_conv3: nonfinite or unbounded input")
			}
		}
	}
	out := make([]float64, h*w*co)
	for y := int64(0); y < h; y++ {
		for xx := int64(0); xx < w; xx++ {
			for c := int64(0); c < co; c++ {
				sum := bias[c]
				for ky := int64(0); ky < 3; ky++ {
					for kx := int64(0); kx < 3; kx++ {
						iy, ix := y+ky-1, xx+kx-1
						if iy >= 0 && iy < h && ix >= 0 && ix < w {
							ia, ib := (iy*w+ix)*ci, (c*9+ky*3+kx)*ci
							for j := int64(0); j < ci; j++ {
								product := float64(x[ia+j] * weights[ib+j])
								sum += product
							}
						}
					}
				}
				out[(y*w+xx)*co+c] = sum
			}
		}
	}
	return Val{K: 1, A: out}
}
