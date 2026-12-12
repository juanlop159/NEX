package main

import "math"

// Same two-pass population statistics and rounded affine/SiLU operations
// as the NEX reference. No intermediate normalised activation allocation.
func tensorGroupSiLU(a []Val) Val {
	for i := 0; i < 3; i++ {
		if a[i].K != 1 { fail("tensor_gsilu: expected arrays") }
	}
	dim := func(v Val) int64 {
		if v.K != 0 || !(v.N >= 1 && v.N <= 1048576 && v.N == math.Trunc(v.N)) { fail("tensor_gsilu: invalid dimensions") }
		return int64(v.N)
	}
	h, w, c, groups := dim(a[3]), dim(a[4]), dim(a[5]), dim(a[6])
	eps := a[7].N
	if c%groups != 0 || a[7].K != 0 || !(eps > 0 && eps <= 1) { fail("tensor_gsilu: invalid dimensions") }
	rows := h*w
	x, gain, bias := a[0].A, a[1].A, a[2].A
	if rows*c > 1048576 || int64(len(x)) != rows*c || int64(len(gain)) != c || int64(len(bias)) != c { fail("tensor_gsilu: shape or work limit") }
	for _, v := range [][]float64{x,gain,bias} {
		for _, z := range v { if !(math.Abs(z) <= 1e100) { fail("tensor_gsilu: nonfinite or unbounded input") } }
	}
	out := make([]float64,len(x))
	width := c/groups
	count := float64(rows*width)
	for g:=int64(0);g<groups;g++ {
		start:=g*width
		mean:=0.0
		for i:=int64(0);i<rows;i++ {
			for j:=int64(0);j<width;j++ { mean+=x[i*c+start+j] }
		}
		mean/=count
		variance:=0.0
		for i:=int64(0);i<rows;i++ {
			for j:=int64(0);j<width;j++ {
				z:=x[i*c+start+j]-mean
				variance+=float64(z*z)
			}
		}
		den:=math.Sqrt(variance/count+eps)
		for i:=int64(0);i<rows;i++ {
			for j:=int64(0);j<width;j++ {
				ch:=start+j
				at:=i*c+ch
				norm:=float64((x[at]-mean)/den*gain[ch])+bias[ch]
				if norm>=0 { out[at]=norm/(1+math.Exp(0-norm)) } else {
					e:=math.Exp(norm)
					out[at]=norm*e/(1+e)
				}
			}
		}
	}
	return Val{K:1,A:out}
}
