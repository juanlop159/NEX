//go:build nexvision

package main

import "math"

// Linear-light spherical texture with a periodic U seam. Its yaw is
// supplied by the scene program in turns, independent of sample count.
type vrTexture struct {
	pixels []float64
	w, h   int
	yaw    float64
}

func (t *vrTexture) at(x, y int) vrVec {
	v := vrXYZ(t.pixels, 3*(y*t.w+x)).scale(1. / 255)
	return v.mul(v)
}
func (t *vrTexture) sample(n vrVec) vrVec {
	u := math.Atan2(n.x, n.z)/(2*math.Pi) + .5 + t.yaw
	v := .5 - math.Asin(max(-1, min(1, n.y)))/math.Pi
	x := (u - math.Floor(u)) * float64(t.w)
	y := v * float64(t.h-1)
	i, j := int(x)%t.w, min(t.h-1, int(y))
	k, l := (i+1)%t.w, min(j+1, t.h-1)
	a, b := x-math.Floor(x), y-float64(j)
	return t.at(i, j).mix(t.at(k, j), a).mix(t.at(i, l).mix(t.at(k, l), a), b)
}
func init() {
	if _, ok := arities["vision_points"]; ok {
		panic("duplicate scene kernel")
	}
	arities["vision_points"] = 6
	extraKernels["vision_points"] = visionPoints
}

// Project small emissive points against a measured primary-ray Z pass.
// The aperture increases the footprint, conserving projected light energy.
// Input particles are world-space positions, radius, packed color and gain.
func visionPoints(a []Val) Val {
	w, h := vrNat(a[0].num(), 1, 1920), vrNat(a[1].num(), 1, 1920)
	vrNeed(w*h <= 2097152)
	rgb := vrNumbers(a[2], 3*w*h)
	depth := vrNumbers(a[3], w*h)
	for _, channel := range rgb {
		vrBound(channel, 0, 255)
	}
	for _, distance := range depth {
		vrBound(distance, 0, vrFar)
	}
	cam := vrCamera(a[4])
	points := *a[5].list()
	vrNeed(len(points) <= 8192)
	y := append([]float64(nil), rgb...)
	f := float64(h) * .5 / cam.tan
	var total int
	for _, p := range points {
		q := vrNumbers(p, 6)
		v := vrXYZ(q, 0).sub(cam.eye)
		z := cam.forward.dot(v)
		radius := vrBound(q[3], .000001, 1e3)
		vrNat(q[4], 0, 16777215)
		gain := vrBound(q[5], 0, 1000)
		if z <= vrEps {
			continue
		}
		px := .5*float64(w) + f*cam.right.dot(v)/z
		py := .5*float64(h) - f*cam.up.dot(v)/z
		r := f * radius / z
		blur := cam.aperture * f * math.Abs(1/z-1/cam.focus)
		b := math.Sqrt(.36 + r*r + blur*blur)
		if px+2*b < 0 || py+2*b < 0 || px-2*b > float64(w) || py-2*b > float64(h) {
			continue
		}
		x0, x1 := max(0, int(math.Floor(px-2*b))), min(w, int(math.Ceil(px+2*b)))
		y0, y1 := max(0, int(math.Floor(py-2*b))), min(h, int(math.Ceil(py+2*b)))
		total += (x1 - x0) * (y1 - y0)
		vrNeed(total <= 16_000_000)
		color := vrRGB(q[4]).scale(gain * r * r / (b * b))
		distance := math.Sqrt(v.dot(v))
		for j := y0; j < y1; j++ {
			for i := x0; i < x1; i++ {
				at := j*w + i
				if depth[at] > 0 && depth[at] < distance-radius {
					continue
				}
				dx, dy := float64(i)+.5-px, float64(j)+.5-py
				rho := (dx*dx + dy*dy) / (b * b)
				if rho >= 4 {
					continue
				}
				alpha := math.Exp(-1.72 * rho)
				for channel, light := range [3]float64{color.x, color.y, color.z} {
					k := at*3 + channel
					y[k] += (255 - y[k]) * clamp01(alpha*light)
				}
			}
		}
	}
	return Val{K: 1, A: y}
}
