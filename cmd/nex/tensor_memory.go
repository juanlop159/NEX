package main

import "math"

func tensorDiff(a []Val) Val {
	if a[0].K != 1 || a[1].K != 1 { fail("tensor_diff: expected arrays") }
	v := a[2]
	if v.K != 0 || !(v.N >= 1 && v.N <= 1048576 && v.N == math.Trunc(v.N)) { fail("tensor_diff: invalid dimensions") }
	x,y := a[0].A,a[1].A
	c := int(v.N)
	if len(x)<1 || len(x)>1048576 || len(y)!=len(x) || len(x)%c!=0 { fail("tensor_diff: shape limit") }
	out := make([]float64,len(x)/c)
	for i,z := range x {
		q := y[i]
		if !(math.Abs(z)<=1e100 && math.Abs(q)<=1e100) { fail("tensor_diff: assert nonfinite or unbounded input") }
		if z!=q { out[i/c]=1 }
	}
	return Val{K:1,A:out}
}
func tensorBlit(a []Val) Val {
	if a[0].K!=1 || a[1].K!=1 { fail("tensor_blit: expected arrays") }
	span := func(v Val) int {
		if v.K!=0 || !(v.N>=0 && v.N<=1048576 && v.N==math.Trunc(v.N)) { fail("tensor_blit: invalid span") }
		return int(v.N)
	}
	dst,src := a[0].A,a[1].A
	di,si,n := span(a[2]),span(a[3]),span(a[4])
	if len(dst)>1048576 || len(src)>1048576 || di>len(dst) || si>len(src) || n>len(dst)-di || n>len(src)-si { fail("tensor_blit: invalid span") }
	copy(dst[di:di+n],src[si:si+n])
	return Val{K:0,N:0}
}
func tensorValid(a []Val) Val {
	if a[0].K!=1 { fail("tensor_valid: expected array") }
	x := a[0].A
	if len(x)<1 || len(x)>1048576 { fail("tensor_valid: shape limit") }
	for _,v := range x { if !(math.Abs(v)<=1e100) { return Val{K:0,N:0} } }
	return Val{K:0,N:1}
}
