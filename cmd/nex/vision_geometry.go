//go:build nexvision

package main

// Geometry for the optional hosted ray query. A ray direction is a unit
// vector, and returned distance is in the scene's world units. +Y is up.
import "math"

type vrVec struct{ x, y, z float64 }

func (a vrVec) plus(b vrVec) vrVec    { return vrVec{a.x + b.x, a.y + b.y, a.z + b.z} }
func (a vrVec) sub(b vrVec) vrVec     { return vrVec{a.x - b.x, a.y - b.y, a.z - b.z} }
func (a vrVec) mul(b vrVec) vrVec     { return vrVec{a.x * b.x, a.y * b.y, a.z * b.z} }
func (a vrVec) scale(b float64) vrVec { return vrVec{a.x * b, a.y * b, a.z * b} }
func (a vrVec) dot(b vrVec) float64   { return a.x*b.x + a.y*b.y + a.z*b.z }
func (a vrVec) cross(b vrVec) vrVec {
	return vrVec{a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x}
}
func (a vrVec) unit() vrVec {
	l := a.dot(a)
	if l < 1e-20 {
		return vrVec{}
	}
	return a.scale(1 / math.Sqrt(l))
}
func (a vrVec) mix(b vrVec, t float64) vrVec { return a.plus(b.sub(a).scale(t)) }
func (a vrVec) max() float64                 { return max(a.x, a.y, a.z) }
func (a vrVec) reflect(n vrVec) vrVec        { return a.sub(n.scale(2 * a.dot(n))) }
func vrRGB(c float64) vrVec {
	r, g, b := float64(int(c)>>16)/255, float64(int(c)>>8&255)/255, float64(int(c)&255)/255
	return vrVec{r * r, g * g, b * b}
}
func vrXYZ(a []float64, i int) vrVec { return vrVec{a[i], a[i+1], a[i+2]} }
func vrNeed(ok bool) {
	if !ok {
		fail("vision scene: invalid shape, value or work budget")
	}
}
func vrNat(v float64, lo, hi int) int {
	vrNeed(v >= float64(lo) && v <= float64(hi) && v == math.Trunc(v))
	return int(v)
}
func vrBound(a, lo, hi float64) float64 { vrNeed(a >= lo && a <= hi); return a }
func vrNumbers(v Val, count int) []float64 {
	a := v.arr()
	vrNeed(len(a) == count)
	for _, z := range a {
		vrNeed(math.Abs(z) <= 1e8)
	}
	return a
}

const vrEps = 1e-5
const vrFar = 1e5

type vrShape struct {
	mapRGB                                                 *vrTexture
	kind                                                   int // 0 sphere, 1 closed annular cylinder, 2 plane
	center, axis, base                                     vrVec
	outer, inner, half, metal, rough, emission, ior, waves float64
	id                                                     int
}
type vrContact struct {
	t   float64
	n   vrVec
	obj *vrShape
}

func vrParseShape(v Val) vrShape {
	a := vrNumbers(v, 17)
	axis := vrXYZ(a, 4).unit()
	vrNeed(axis.dot(axis) > .99)
	vrNat(a[10], 0, 16777215)
	s := vrShape{kind: vrNat(a[0], 0, 2), center: vrXYZ(a, 1), axis: axis,
		outer: vrBound(a[7], 0, 10000), inner: vrBound(a[8], 0, 10000), half: vrBound(a[9], 0, 10000),
		base: vrRGB(a[10]), metal: vrBound(a[11], 0, 1), rough: vrBound(a[12], .01, 1),
		emission: vrBound(a[13], 0, 1000), ior: vrBound(a[14], 0, 3), waves: vrBound(a[15], 0, 1),
		id: vrNat(a[16], 1, 65535)}
	switch s.kind {
	case 0:
		vrNeed(s.outer >= .0001 && s.half == 0 && s.inner == 0 && s.waves == 0)
	case 1:
		vrNeed(s.outer >= .0001 && s.inner < s.outer && s.half >= .0001 && s.ior == 0 && s.waves == 0)
	case 2:
		vrNeed(s.outer == 0 && s.half == 0 && s.inner == 0 && s.ior == 0)
	}
	vrNeed(s.ior == 0 || (s.ior > 1 && s.metal == 0))
	return s
}

// The first positive root is the visible interface. Also handle normal
// rays through the hole, the back wall, inside origins and grazing rays.
func (s *vrShape) intersect(o, d vrVec, hit *vrContact) {
	p := o.sub(s.center)
	if s.kind == 2 {
		den := s.axis.dot(d)
		if math.Abs(den) < 1e-10 {
			return
		}
		t := -p.dot(s.axis) / den
		if t > vrEps && t < hit.t {
			*hit = vrContact{t, s.axis, s}
		}
		return
	}
	along := p.dot(d)
	// Measure from the closest point on the ray's line. Subtracting
	// squared distances to the origin loses tiny radii at large ranges.
	closest := p.sub(d.scale(along))
	delta := s.outer*s.outer - closest.dot(closest)
	if s.kind == 0 {
		if delta < 0 {
			return
		}
		root := math.Sqrt(delta)
		t := -along - root
		if t <= vrEps {
			t = -along + root
		}
		if t > vrEps && t < hit.t {
			*hit = vrContact{t, p.plus(d.scale(t)).unit(), s}
		}
		return
	}
	// Bounding sphere excludes most camera rays before the annulus test.
	if delta < -s.half*s.half || (along >= 0 && p.dot(p) > s.outer*s.outer+s.half*s.half) {
		return
	}
	hv, hd := p.dot(s.axis), d.dot(s.axis)
	radial := p.sub(s.axis.scale(hv))
	v := d.sub(s.axis.scale(hd))
	a := v.dot(v)
	best, face := hit.t, 0
	if math.Abs(hd) > 1e-10 {
		for side := -1; side <= 1; side += 2 {
			t := (float64(side)*s.half - hv) / hd
			if t > vrEps && t < best {
				q := radial.plus(v.scale(t))
				r2 := q.dot(q)
				if r2 >= s.inner*s.inner && r2 <= s.outer*s.outer {
					best, face = t, side
				}
			}
		}
	}
	if a > 1e-14 {
		mid := -radial.dot(v) / a
		q := radial.plus(v.scale(mid))
		dist2 := q.dot(q)
		for side := -1; side <= 1; side += 2 {
			r := s.outer
			if side < 0 {
				r = s.inner
				if r == 0 {
					continue
				}
			}
			delta := r*r - dist2
			if delta < 0 {
				continue
			}
			root := math.Sqrt(delta / a)
			for sign := -1; sign <= 1; sign += 2 {
				t := mid + float64(sign)*root
				if t > vrEps && t < best && math.Abs(hv+t*hd) <= s.half {
					best, face = t, 2*side
				}
			}
		}
	}
	if face == 0 {
		return
	}
	// Smooth only the shading normal at the edge. Geometry and reported
	// depths remain those of the closed analytic primitive.
	rv := radial.plus(v.scale(best))
	radius := math.Sqrt(rv.dot(rv))
	rn := rv.unit()
	side, slope := 1., 1.
	h := hv + best*hd
	if h < 0 {
		side = -1
	}
	border := s.outer - radius
	if s.inner > 0 && radius-s.inner < border {
		slope = -1
		border = radius - s.inner
	}
	bevel := min(.35*s.half, .23*(s.outer-s.inner))
	n := s.axis.scale(side * clamp01(1-(s.half-math.Abs(h))/bevel)).plus(rn.scale(slope * clamp01(1-border/bevel))).unit()
	if n.dot(n) < .9 {
		if face == 1 || face == -1 {
			n = s.axis.scale(float64(face))
		} else {
			n = rn.scale(float64(face) / 2)
		}
	}
	*hit = vrContact{best, n, s}
}
func vrHit(objects []vrShape, o, d vrVec, limit float64) vrContact {
	hit := vrContact{t: limit}
	for i := range objects {
		objects[i].intersect(o, d, &hit)
	}
	return hit
}
