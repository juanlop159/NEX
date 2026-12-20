package main

import "math"

// ray_dome(xy, axis, view, depth, index) projects parallel camera rays
// through a spherical cap onto its base. The apex is the origin and the
// sphere radius is the unit of length. The base lies at dot(P,axis)=-depth.
// Each (x,y,0) is on a line towards the camera, in direction view.
func studioDome(xy, axis, view []float64, depth, index float64) Val {
	if len(xy) == 0 || len(xy)%2 != 0 || len(xy)/2 > 1048576/6 ||
		!(depth > 0 && depth <= 1 && index >= 1 && index <= 4) {
		fail("invalid dome dimensions or medium")
	}
	unit := func(v []float64) (float64, float64, float64) {
		if len(v) != 3 || !(v[2] >= .1) {
			fail("expected front-facing dome vector")
		}
		n := math.Sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
		if !(math.Abs(n-1) <= 1e-6) {
			fail("expected unit dome vector")
		}
		return v[0] / n, v[1] / n, v[2] / n
	}
	ax, ay, az := unit(axis)
	vx, vy, vz := unit(view)
	facing := ax*vx + ay*vy + az*vz
	if facing < .05 {
		fail("dome base faces away from camera")
	}
	eta := 1 / index
	k := 1 - eta*eta
	out := make([]float64, 3*len(xy))
	for i := 0; i < len(xy); i += 2 {
		x, y := xy[i], xy[i+1]
		if !(math.Abs(x) <= 32 && math.Abs(y) <= 32) {
			fail("invalid dome coordinate")
		}
		// Closest point on the viewing line relative to the sphere centre.
		s := facing + x*vx + y*vy
		hx, hy, hz := x+ax-s*vx, y+ay-s*vy, az-s*vz
		c2 := 1 - (hx*hx + hy*hy + hz*hz)
		if c2 <= 0 {
			continue
		}
		c := math.Sqrt(c2)
		nx, ny, nz := hx+c*vx, hy+c*vy, hz+c*vz
		na := nx*ax + ny*ay + nz*az
		height := na - (1 - depth)
		if height < 0 {
			continue
		}
		// Snell transmission into a denser medium, followed by a ray/plane
		// intersection. Rationalize to retain precision at index near one.
		g := k / (math.Sqrt(k+eta*eta*c2) + eta*c)
		d := height / (eta*facing + g*na)
		px := nx - d*(eta*vx+g*nx)
		py := ny - d*(eta*vy+g*ny)
		pz := nz - d*(eta*vz+g*nz)
		// Inverse minimal rotation carrying +Z to the cap axis.
		t := pz + (ax*px+ay*py)/(1+az)
		j := i * 3
		out[j], out[j+1] = px-ax*t, py-ay*t
		out[j+2], out[j+3], out[j+4], out[j+5] = nx, ny, nz, c
	}
	return Val{A: out, K: 1}
}
