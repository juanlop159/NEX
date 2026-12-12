package main

import "math"

// Packed-head scalar compatibility; match the VM's ordered softmax passes.
func tensorMHA(args []Val) Val {
	for i := 0; i < 3; i++ {
		if args[i].K != 1 {
			fail("tensor_mha: expected arrays")
		}
	}
	dim := func(v Val) int64 {
		if v.K != 0 || !(v.N >= 1 && v.N <= 1048576 && v.N == math.Trunc(v.N)) {
			fail("tensor_mha: invalid dimensions")
		}
		return int64(v.N)
	}
	nq, nk, h, d, dv := dim(args[3]), dim(args[4]), dim(args[5]), dim(args[6]), dim(args[7])
	q, k, v := args[0].A, args[1].A, args[2].A
	if nq*h*d > 1048576 || nk*h*d > 1048576 || nk*h*dv > 1048576 ||
		nq*h*dv > 1048576 || int64(len(q)) != nq*h*d ||
		int64(len(k)) != nk*h*d || int64(len(v)) != nk*h*dv {
		fail("tensor_mha: shape or work limit")
	}
	if nq*nk*h*(d+dv) > 50000000 {
		fail("tensor_mha: shape or work limit")
	}
	for _, a := range [][]float64{q,k,v} {
		for _, x := range a {
			if !(math.Abs(x) <= 1e100) {
				fail("tensor_mha: nonfinite or unbounded input")
			}
		}
	}
	out := make([]float64,nq*h*dv)
	scores := make([]float64,nk)
	scale := math.Sqrt(float64(d))
	for head := int64(0); head < h; head++ {
		for i := int64(0); i < nq; i++ {
			qi, dst := (i*h+head)*d, (i*h+head)*dv
			high := -1e300
			for j := int64(0); j < nk; j++ {
				kj := (j*h+head)*d
				z := 0.0
				for t := int64(0); t < d; t++ {
					product := float64(q[qi+t]*k[kj+t])
					z += product
				}
				s := z/scale
				scores[j] = s
				high = math.Max(high,s)
			}
			sum := 0.0
			for j := int64(0); j < nk; j++ {
				scores[j] = math.Exp(scores[j]-high)
				sum += scores[j]
			}
			for j := int64(0); j < nk; j++ {
				p := scores[j]/sum
				src := (j*h+head)*dv
				for t := int64(0); t < dv; t++ {
					product := float64(p*v[src+t])
					out[dst+t] += product
				}
			}
		}
	}
	return Val{K:1,A:out}
}
