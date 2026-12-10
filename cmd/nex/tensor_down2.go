package main

import "math"

// Stride-two 3x3 valid convolution with implicit bottom/right zero padding.
func tensorDown2(args []Val) Val {
	for i := 0; i < 3; i++ {
		if args[i].K != 1 {
			fail("tensor_down2: expected arrays")
		}
	}
	dim := func(v Val) int64 {
		if v.K != 0 || !(v.N >= 1 && v.N <= 1048576 && v.N == math.Trunc(v.N)) {
			fail("tensor_down2: invalid dimensions")
		}
		return int64(v.N)
	}
	h, w, ci, co := dim(args[3]), dim(args[4]), dim(args[5]), dim(args[6])
	if h%2 != 0 || w%2 != 0 { fail("tensor_down2: invalid dimensions") }
	oh, ow := h/2, w/2
	x, weights, bias := args[0].A, args[1].A, args[2].A
	if h*w*ci > 1048576 || oh*ow*co > 1048576 || co*9*ci > 1048576 ||
		int64(len(x)) != h*w*ci || int64(len(weights)) != co*9*ci || int64(len(bias)) != co {
		fail("tensor_down2: shape or work limit")
	}
	if oh*ow*co*9*ci > 50000000 {
		fail("tensor_down2: shape or work limit")
	}
	for _, a := range [][]float64{x, weights, bias} {
		for _, v := range a {
			if !(math.Abs(v) <= 1e100) {
				fail("tensor_down2: nonfinite or unbounded input")
			}
		}
	}
	out := make([]float64, oh*ow*co)
	for y := int64(0); y < oh; y++ {
		for xx := int64(0); xx < ow; xx++ {
			for c := int64(0); c < co; c++ {
				sum := bias[c]
				for ky := int64(0); ky < 3; ky++ {
					for kx := int64(0); kx < 3; kx++ {
						iy, ix := 2*y+ky, 2*xx+kx
						if iy >= 0 && iy < h && ix >= 0 && ix < w {
							ia, ib := (iy*w+ix)*ci, (c*9+ky*3+kx)*ci
							for j := int64(0); j < ci; j++ {
								product := float64(x[ia+j] * weights[ib+j])
								sum += product
							}
						}
					}
				}
				out[(y*ow+xx)*co+c] = sum
			}
		}
	}
	return Val{K: 1, A: out}
}
