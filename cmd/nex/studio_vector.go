package main

// VECTOR: paths, exact-coverage rasterisation, strokes, SVG, booleans.
//
// A path is a flat array of numbers, one command after another:
//
//	0 M x y                         move
//	1 L x y                         line
//	2 Q cx cy x y                   quadratic Bezier
//	3 C c1x c1y c2x c2y x y         cubic Bezier
//	4 A rx ry rot large sweep x y   SVG elliptical arc (rot in degrees, flags 0 or 1)
//	5 Z                             close
//
// An empty array is the empty path. A matrix is six numbers [a b c d e f]:
// x' = a x + c y + e, y' = b x + d y + f (the SVG convention). Every kernel is a
// pure function: it returns a new value and never changes its arguments.
// Nothing here is shared with the NEX reference implementations in
// tests/vector*.nex, which are written from the definitions, not from this file.

import (
	"math"
	"strconv"
	"strings"
)

const (
	vecMaxCmds   = 1000000  // commands in one path
	vecMaxPoints = 4000000  // flattened points from one call
	vecMaxCoord  = 1e9      // |coordinate| limit, so nothing overflows into inf
	vecMinTol    = 1e-6     // flatness tolerance bounds
	vecMaxTol    = 1000.0
	vecMaxDepth  = 24       // de Casteljau depth per curve
)

var vectorArities = map[string]int{
	"vec_path_parse":  1,
	"vec_path_format": 1,
	"vec_transform":   2,
	"vec_bounds":      2,
	"vec_flatten":     3,
	"vec_length":      2,
	"vec_area":        2,
	"vec_stroke":      9,
	"vec_fill":        8,
	"vec_mask":        4,
	"vec_bool":        6,
	"vec_svg_read":    1,
	"vec_svg_write":   1,
}

type vpt struct{ x, y float64 }

type vmat [6]float64

var vIdentity = vmat{1, 0, 0, 1, 0, 0}

func (m vmat) apply(p vpt) vpt {
	return vpt{m[0]*p.x + m[2]*p.y + m[4], m[1]*p.x + m[3]*p.y + m[5]}
}

// mul returns the matrix that applies b first and then a (a*b in column-vector notation).
func (a vmat) mul(b vmat) vmat {
	return vmat{
		a[0]*b[0] + a[2]*b[1], a[1]*b[0] + a[3]*b[1],
		a[0]*b[2] + a[2]*b[3], a[1]*b[2] + a[3]*b[3],
		a[0]*b[4] + a[2]*b[5] + a[4], a[1]*b[4] + a[3]*b[5] + a[5],
	}
}

func (m vmat) det() float64 { return m[0]*m[3] - m[1]*m[2] }

func (m vmat) inverse() (vmat, bool) {
	d := m.det()
	if !(math.Abs(d) > 1e-300) || math.IsInf(d, 0) {
		return vmat{}, false
	}
	r := vmat{m[3] / d, -m[1] / d, -m[2] / d, m[0] / d, 0, 0}
	r[4] = -(r[0]*m[4] + r[2]*m[5])
	r[5] = -(r[1]*m[4] + r[3]*m[5])
	return r, true
}

// svd2 returns the singular values (sx >= |sy|, sy negative when the matrix reflects) and the two rotation angles
// of the linear part: L = Rot(phi) diag(sx, sy) Rot(theta).
func (m vmat) svd2() (sx, sy, phi, theta float64) {
	e, f := (m[0]+m[3])/2, (m[0]-m[3])/2
	g, h := (m[1]+m[2])/2, (m[1]-m[2])/2
	q, r := math.Hypot(e, h), math.Hypot(f, g)
	sx, sy = q+r, q-r
	a1, a2 := math.Atan2(g, f), math.Atan2(h, e)
	return sx, sy, (a2 + a1) / 2, (a2 - a1) / 2
}

func (m vmat) maxScale() float64 { sx, _, _, _ := m.svd2(); return sx }

func vecMatrix(v Val) vmat {
	a := v.arr()
	if len(a) != 6 {
		fail("vector: a matrix has six numbers [a b c d e f]")
	}
	var m vmat
	for i, x := range a {
		if math.IsNaN(x) || math.IsInf(x, 0) || math.Abs(x) > vecMaxCoord {
			fail("vector: matrix entry %d is not finite or too large", i)
		}
		m[i] = x
	}
	return m
}

func vecTol(v Val) float64 {
	t := v.num()
	if math.IsNaN(t) || t < vecMinTol || t > vecMaxTol {
		fail("vector: tolerance must be between %g and %g", vecMinTol, float64(vecMaxTol))
	}
	return t
}

func vecArgNum(v Val, name string, lo, hi float64) float64 {
	x := v.num()
	if math.IsNaN(x) || x < lo || x > hi {
		fail("vector: %s must be between %g and %g", name, lo, hi)
	}
	return x
}

// vecOpLen is the number of numbers of each command, opcode included.
var vecOpLen = [6]int{3, 3, 5, 7, 8, 1}

// vecCheck validates a path array completely: every command known, complete, finite and bounded.
func vecCheck(p []float64) {
	if len(p) > vecMaxCmds*8 {
		fail("vector: path too long")
	}
	n := 0
	started := false
	for i := 0; i < len(p); {
		o := p[i]
		if o != math.Trunc(o) || o < 0 || o > 5 {
			fail("vector: path command %d is not a known opcode (0 M, 1 L, 2 Q, 3 C, 4 A, 5 Z)", n)
		}
		k := vecOpLen[int(o)]
		if i+k > len(p) {
			fail("vector: path command %d is cut short", n)
		}
		if o == 0 {
			started = true
		} else if !started {
			fail("vector: a path must start with a move")
		}
		for j := 1; j < k; j++ {
			x := p[i+j]
			if math.IsNaN(x) || math.IsInf(x, 0) || math.Abs(x) > vecMaxCoord {
				fail("vector: path command %d has a coordinate that is not finite or exceeds %g", n, vecMaxCoord)
			}
		}
		if o == 4 {
			if p[i+4] != 0 && p[i+4] != 1 || p[i+5] != 0 && p[i+5] != 1 {
				fail("vector: arc flags must be 0 or 1")
			}
		}
		i += k
		n++
		if n > vecMaxCmds {
			fail("vector: more than %d path commands", vecMaxCmds)
		}
	}
}

// vecWalk calls fn for every command of a checked path.
func vecWalk(p []float64, fn func(op int, v []float64)) {
	for i := 0; i < len(p); {
		op := int(p[i])
		k := vecOpLen[op]
		fn(op, p[i+1:i+k])
		i += k
	}
}

// ---- arcs ---------------------------------------------------------------------------------------------------------

// vecArc is an arc in centre form: point(t) = c + R(phi) (rx cos t, ry sin t), t from t0 to t0+dt.
type vecArc struct {
	cx, cy, rx, ry, phi, t0, dt float64
}

func (a vecArc) at(t float64) vpt {
	c, s := math.Cos(a.phi), math.Sin(a.phi)
	x, y := a.rx*math.Cos(t), a.ry*math.Sin(t)
	return vpt{a.cx + c*x - s*y, a.cy + s*x + c*y}
}

// vecArcCentre converts an SVG endpoint arc to centre form (SVG 1.1 implementation notes F.6.5, with the radii
// scaled up when they cannot span the endpoints). ok is false when the arc is degenerate (a line or a point).
func vecArcCentre(p0 vpt, rx, ry, rotDeg float64, large, sweep bool, p1 vpt) (vecArc, bool) {
	rx, ry = math.Abs(rx), math.Abs(ry)
	if p0 == p1 || rx == 0 || ry == 0 {
		return vecArc{}, false
	}
	phi := rotDeg * math.Pi / 180
	c, s := math.Cos(phi), math.Sin(phi)
	dx, dy := (p0.x-p1.x)/2, (p0.y-p1.y)/2
	x1, y1 := c*dx+s*dy, -s*dx+c*dy
	lam := x1*x1/(rx*rx) + y1*y1/(ry*ry)
	co := 0.0
	if lam > 1 {
		// radii too small: scale them up until the arc is exactly half an ellipse (centre at the midpoint)
		k := math.Sqrt(lam)
		rx, ry = rx*k, ry*k
	} else {
		num := rx*rx*ry*ry - rx*rx*y1*y1 - ry*ry*x1*x1
		den := rx*rx*y1*y1 + ry*ry*x1*x1
		if den > 0 && num > 0 {
			co = math.Sqrt(num / den)
		}
	}
	if large == sweep {
		co = -co
	}
	cxp, cyp := co*rx*y1/ry, -co*ry*x1/rx
	cx := c*cxp - s*cyp + (p0.x+p1.x)/2
	cy := s*cxp + c*cyp + (p0.y+p1.y)/2
	ang := func(ux, uy, vx, vy float64) float64 {
		return math.Atan2(ux*vy-uy*vx, ux*vx+uy*vy)
	}
	t0 := ang(1, 0, (x1-cxp)/rx, (y1-cyp)/ry)
	dt := ang((x1-cxp)/rx, (y1-cyp)/ry, (-x1-cxp)/rx, (-y1-cyp)/ry)
	if !sweep && dt > 0 {
		dt -= 2 * math.Pi
	}
	if sweep && dt < 0 {
		dt += 2 * math.Pi
	}
	return vecArc{cx, cy, rx, ry, phi, t0, dt}, true
}

// vecArcTransform maps the arc (p0 -> p1, radii, rotation, flags) through an affine matrix and returns the arc
// that is exactly the image of the ellipse: new radii, rotation and sweep flag. The large-arc flag is affine invariant.
func vecArcTransform(m vmat, rx, ry, rotDeg float64, sweep bool) (nrx, nry, nrot float64, nsweep bool) {
	phi := rotDeg * math.Pi / 180
	c, s := math.Cos(phi), math.Sin(phi)
	// N = L * R(phi) * diag(rx, ry)
	n := vmat{
		(m[0]*c + m[2]*s) * rx, (m[1]*c + m[3]*s) * rx,
		(-m[0]*s + m[2]*c) * ry, (-m[1]*s + m[3]*c) * ry, 0, 0,
	}
	sx, sy, ph, _ := n.svd2()
	nsweep = sweep
	if m.det() < 0 {
		nsweep = !sweep
	}
	return math.Abs(sx), math.Abs(sy), ph * 180 / math.Pi, nsweep
}

// ---- transform ----------------------------------------------------------------------------------------------------

func vecTransformPath(p []float64, m vmat) []float64 {
	out := make([]float64, 0, len(p))
	vecWalk(p, func(op int, v []float64) {
		out = append(out, float64(op))
		switch op {
		case 0, 1, 2, 3:
			for j := 0; j < len(v); j += 2 {
				q := m.apply(vpt{v[j], v[j+1]})
				out = append(out, q.x, q.y)
			}
		case 4:
			rx, ry, rot, sw := vecArcTransform(m, v[0], v[1], v[2], v[4] == 1)
			q := m.apply(vpt{v[5], v[6]})
			out = append(out, rx, ry, rot, v[3], b2f(sw), q.x, q.y)
		}
	})
	for i, x := range out {
		if math.IsNaN(x) || math.IsInf(x, 0) || math.Abs(x) > vecMaxCoord*1e3 {
			fail("vector: transform overflows (value %d)", i)
		}
	}
	return out
}

func b2f(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

// ---- flatten ------------------------------------------------------------------------------------------------------

// vsub is one flattened subpath. corner[i] is true where the point is a vertex of the original path (the stroke
// uses the requested join there) and false where it only samples the inside of a curve (the stroke rounds there).
type vsub struct {
	pts    []vpt
	corner []bool
	closed bool
	zero   bool // some segment had zero length (so "M p L p" can still draw a round or square dot)
}

type vflat struct {
	subs   []vsub
	total  int
	tol    float64
	cur    *vsub
	last   vpt
	start  vpt
	has    bool
}

func (f *vflat) begin(p vpt) {
	f.subs = append(f.subs, vsub{})
	f.cur = &f.subs[len(f.subs)-1]
	f.cur.pts = append(f.cur.pts, p)
	f.cur.corner = append(f.cur.corner, true)
	f.total++
	f.last, f.start, f.has = p, p, true
}

func (f *vflat) add(p vpt, corner bool) {
	if f.total > vecMaxPoints {
		fail("vector: more than %d flattened points; raise the tolerance or simplify the path", vecMaxPoints)
	}
	if f.cur == nil {
		return
	}
	n := len(f.cur.pts)
	if n > 0 && f.cur.pts[n-1] == p {
		// same point again: keep the "corner" flag if either says corner
		f.cur.zero = true
		if corner {
			f.cur.corner[n-1] = true
		}
		f.last = p
		return
	}
	f.cur.pts = append(f.cur.pts, p)
	f.cur.corner = append(f.cur.corner, corner)
	f.total++
	f.last = p
}

// distSeg is the distance from p to the segment ab.
func distSeg(p, a, b vpt) float64 {
	dx, dy := b.x-a.x, b.y-a.y
	l2 := dx*dx + dy*dy
	if l2 == 0 {
		return math.Hypot(p.x-a.x, p.y-a.y)
	}
	t := ((p.x-a.x)*dx + (p.y-a.y)*dy) / l2
	if t < 0 {
		t = 0
	} else if t > 1 {
		t = 1
	}
	return math.Hypot(p.x-(a.x+t*dx), p.y-(a.y+t*dy))
}

func lerpPt(a, b vpt, t float64) vpt { return vpt{a.x + (b.x-a.x)*t, a.y + (b.y-a.y)*t} }

// cubic flattens a cubic Bezier by subdivision. A piece is emitted as its chord when both inner control points lie
// within tol of the chord segment: the curve is inside the convex hull of its control points and the distance to a
// segment is a convex function, so the whole piece is then within tol of the chord. That makes tol a guarantee.
func (f *vflat) cubic(p0, p1, p2, p3 vpt) {
	type piece struct {
		a, b, c, d vpt
		depth      int
	}
	stack := []piece{{p0, p1, p2, p3, 0}}
	for len(stack) > 0 {
		s := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if s.depth >= vecMaxDepth || (distSeg(s.b, s.a, s.d) <= f.tol && distSeg(s.c, s.a, s.d) <= f.tol) {
			if s.depth >= vecMaxDepth && !(distSeg(s.b, s.a, s.d) <= f.tol && distSeg(s.c, s.a, s.d) <= f.tol) {
				fail("vector: a curve needs more than 2^%d pieces at tolerance %g; raise the tolerance", vecMaxDepth, f.tol)
			}
			f.add(s.d, false)
			continue
		}
		ab, bc, cd := lerpPt(s.a, s.b, .5), lerpPt(s.b, s.c, .5), lerpPt(s.c, s.d, .5)
		abc, bcd := lerpPt(ab, bc, .5), lerpPt(bc, cd, .5)
		m := lerpPt(abc, bcd, .5)
		// push the second half first so the first is popped first
		stack = append(stack, piece{m, bcd, cd, s.d, s.depth + 1}, piece{s.a, ab, abc, m, s.depth + 1})
	}
}

func (f *vflat) quad(p0, p1, p2 vpt) {
	// elevate to a cubic: exact
	f.cubic(p0, lerpPt(p0, p1, 2.0/3), lerpPt(p2, p1, 2.0/3), p2)
}

func (f *vflat) arc(a vecArc) {
	rmax := math.Max(a.rx, a.ry)
	step := math.Pi / 2
	if f.tol < rmax {
		step = 2 * math.Acos(1-f.tol/rmax)
	}
	if step < 1e-9 {
		fail("vector: an arc needs too many pieces at tolerance %g", f.tol)
	}
	n := int(math.Ceil(math.Abs(a.dt) / step))
	if n < 1 {
		n = 1
	}
	if n > vecMaxPoints {
		fail("vector: an arc needs too many pieces at tolerance %g", f.tol)
	}
	for i := 1; i < n; i++ {
		f.add(a.at(a.t0+a.dt*float64(i)/float64(n)), false)
	}
}

// vecFlatten flattens a checked path in its own space with a deviation guarantee of tol.
func vecFlatten(p []float64, tol float64) []vsub {
	f := &vflat{tol: tol}
	vecWalk(p, func(op int, v []float64) {
		switch op {
		case 0:
			f.begin(vpt{v[0], v[1]})
		case 1, 2, 3, 4:
			if f.cur == nil || len(f.cur.pts) == 0 || f.cur.closed {
				// drawing after a close starts a new subpath at the previous start point
				f.begin(f.start)
			}
			from := f.last
			switch op {
			case 1:
				f.add(vpt{v[0], v[1]}, true)
			case 2:
				f.quad(from, vpt{v[0], v[1]}, vpt{v[2], v[3]})
				f.markCorner()
			case 3:
				f.cubic(from, vpt{v[0], v[1]}, vpt{v[2], v[3]}, vpt{v[4], v[5]})
				f.markCorner()
			case 4:
				to := vpt{v[5], v[6]}
				if a, ok := vecArcCentre(from, v[0], v[1], v[2], v[3] == 1, v[4] == 1, to); ok {
					f.arc(a)
				}
				f.add(to, true)
			}
		case 5:
			if f.cur != nil && len(f.cur.pts) > 0 && !f.cur.closed {
				f.cur.closed = true
				// a closed subpath whose last point repeats the first is the same polygon
				n := len(f.cur.pts)
				if n > 1 && f.cur.pts[n-1] == f.cur.pts[0] {
					f.cur.pts = f.cur.pts[:n-1]
					f.cur.corner = f.cur.corner[:n-1]
					f.total--
				}
				f.last = f.start
			}
		}
	})
	return f.subs
}

// markCorner marks the last point (the end of a curve) as an original vertex.
func (f *vflat) markCorner() {
	if f.cur != nil && len(f.cur.corner) > 0 {
		f.cur.corner[len(f.cur.corner)-1] = true
	}
}

// vecFlattenM flattens a path under a matrix, with tol measured in the destination space.
func vecFlattenM(p []float64, m vmat, tol float64) []vsub {
	if m == vIdentity {
		return vecFlatten(p, tol)
	}
	sc := m.maxScale()
	tu := tol
	if sc > 1e-12 {
		tu = tol / sc
	} else {
		tu = vecMaxTol
	}
	subs := vecFlatten(p, tu)
	for i := range subs {
		for j, q := range subs[i].pts {
			subs[i].pts[j] = m.apply(q)
		}
	}
	return subs
}

// ---- bounds, length, area -----------------------------------------------------------------------------------------

type vbox struct{ x0, y0, x1, y1 float64; any bool }

func (b *vbox) add(p vpt) {
	if !b.any {
		b.x0, b.y0, b.x1, b.y1, b.any = p.x, p.y, p.x, p.y, true
		return
	}
	b.x0, b.x1 = math.Min(b.x0, p.x), math.Max(b.x1, p.x)
	b.y0, b.y1 = math.Min(b.y0, p.y), math.Max(b.y1, p.y)
}

// bezRoots returns the t in (0,1) where the derivative of the 1-D cubic with control values a,b,c,d vanishes.
func bezRoots(a, b, c, d float64) []float64 {
	// derivative / 3 = (b-a)(1-t)^2 + 2(c-b)(1-t)t + (d-c)t^2 = A t^2 + B t + C
	A := (b - a) - 2*(c-b) + (d - c)
	B := 2*(c-b) - 2*(b-a)
	C := b - a
	var r []float64
	if math.Abs(A) < 1e-14*(math.Abs(B)+math.Abs(C)+1e-300) {
		if B != 0 {
			r = append(r, -C/B)
		}
	} else {
		disc := B*B - 4*A*C
		if disc >= 0 {
			sq := math.Sqrt(disc)
			r = append(r, (-B+sq)/(2*A), (-B-sq)/(2*A))
		}
	}
	out := r[:0]
	for _, t := range r {
		if t > 0 && t < 1 {
			out = append(out, t)
		}
	}
	return out
}

func cubicAt(p0, p1, p2, p3 vpt, t float64) vpt {
	u := 1 - t
	return vpt{
		u*u*u*p0.x + 3*u*u*t*p1.x + 3*u*t*t*p2.x + t*t*t*p3.x,
		u*u*u*p0.y + 3*u*u*t*p1.y + 3*u*t*t*p2.y + t*t*t*p3.y,
	}
}

// vecBounds is the exact bounding box of the path (curve extrema, not control points).
func vecBounds(p []float64) (vbox, bool) {
	var b vbox
	var cur, start vpt
	vecWalk(p, func(op int, v []float64) {
		switch op {
		case 0:
			cur = vpt{v[0], v[1]}
			start = cur
			b.add(cur)
		case 1:
			cur = vpt{v[0], v[1]}
			b.add(cur)
		case 2, 3:
			var c1, c2, e vpt
			if op == 2 {
				q1 := vpt{v[0], v[1]}
				e = vpt{v[2], v[3]}
				c1, c2 = lerpPt(cur, q1, 2.0/3), lerpPt(e, q1, 2.0/3)
			} else {
				c1, c2, e = vpt{v[0], v[1]}, vpt{v[2], v[3]}, vpt{v[4], v[5]}
			}
			b.add(e)
			for _, t := range bezRoots(cur.x, c1.x, c2.x, e.x) {
				b.add(cubicAt(cur, c1, c2, e, t))
			}
			for _, t := range bezRoots(cur.y, c1.y, c2.y, e.y) {
				b.add(cubicAt(cur, c1, c2, e, t))
			}
			cur = e
		case 4:
			to := vpt{v[5], v[6]}
			b.add(to)
			if a, ok := vecArcCentre(cur, v[0], v[1], v[2], v[3] == 1, v[4] == 1, to); ok {
				c, s := math.Cos(a.phi), math.Sin(a.phi)
				// x'(t) = 0 and y'(t) = 0
				cands := []float64{math.Atan2(-a.ry*s, a.rx*c), math.Atan2(a.ry*c, a.rx*s)}
				for _, t := range cands {
					for _, k := range []float64{0, math.Pi} {
						tt := t + k
						// is tt inside [t0, t0+dt] modulo 2pi?
						d := math.Mod(tt-a.t0, 2*math.Pi)
						if a.dt >= 0 {
							if d < 0 {
								d += 2 * math.Pi
							}
							if d <= a.dt {
								b.add(a.at(tt))
							}
						} else {
							if d > 0 {
								d -= 2 * math.Pi
							}
							if d >= a.dt {
								b.add(a.at(tt))
							}
						}
					}
				}
			}
			cur = to
		case 5:
			cur = start
		}
	})
	return b, b.any
}

// vecArea is the exact signed area of the path (each subpath closed implicitly), by Green's theorem:
// A = 1/2 \oint (x dy - y dx). Lines and Beziers are integrated in closed form (Gauss-Legendre of sufficient
// degree); arcs by the closed form of the ellipse sector.
func vecArea(p []float64) float64 {
	var cur, start vpt
	var area float64
	closeSub := func() {
		area += (cur.x*start.y - start.x*cur.y) / 2
		cur = start
	}
	open := false
	vecWalk(p, func(op int, v []float64) {
		switch op {
		case 0:
			if open {
				closeSub()
			}
			cur = vpt{v[0], v[1]}
			start = cur
			open = true
		case 1:
			q := vpt{v[0], v[1]}
			area += (cur.x*q.y - q.x*cur.y) / 2
			cur = q
		case 2, 3:
			var c1, c2, e vpt
			if op == 2 {
				q1 := vpt{v[0], v[1]}
				e = vpt{v[2], v[3]}
				c1, c2 = lerpPt(cur, q1, 2.0/3), lerpPt(e, q1, 2.0/3)
			} else {
				c1, c2, e = vpt{v[0], v[1]}, vpt{v[2], v[3]}, vpt{v[4], v[5]}
			}
			// (1/2)(x y' - y x') has degree 5: a 3-point Gauss-Legendre rule is exact
			gx := []float64{-0.7745966692414834, 0, 0.7745966692414834}
			gw := []float64{5.0 / 9, 8.0 / 9, 5.0 / 9}
			var s float64
			for k := range gx {
				t := (gx[k] + 1) / 2
				u := 1 - t
				px := cubicAt(cur, c1, c2, e, t)
				dx := 3 * (u*u*(c1.x-cur.x) + 2*u*t*(c2.x-c1.x) + t*t*(e.x-c2.x))
				dy := 3 * (u*u*(c1.y-cur.y) + 2*u*t*(c2.y-c1.y) + t*t*(e.y-c2.y))
				s += gw[k] * (px.x*dy - px.y*dx) / 2
			}
			area += s / 2
			cur = e
		case 4:
			to := vpt{v[5], v[6]}
			if a, ok := vecArcCentre(cur, v[0], v[1], v[2], v[3] == 1, v[4] == 1, to); ok {
				// x dy - y dx for the ellipse is c x c' + ..., integrate numerically with 24-point Gauss per quarter turn
				pieces := int(math.Ceil(math.Abs(a.dt)/(math.Pi/2))) + 1
				gx := gaussX16
				gw := gaussW16
				c, s := math.Cos(a.phi), math.Sin(a.phi)
				var sum float64
				for i := 0; i < pieces; i++ {
					ta := a.t0 + a.dt*float64(i)/float64(pieces)
					tb := a.t0 + a.dt*float64(i+1)/float64(pieces)
					h := (tb - ta) / 2
					mid := (ta + tb) / 2
					for k := range gx {
						t := mid + h*gx[k]
						ex, ey := a.rx*math.Cos(t), a.ry*math.Sin(t)
						dex, dey := -a.rx*math.Sin(t), a.ry*math.Cos(t)
						px, py := a.cx+c*ex-s*ey, a.cy+s*ex+c*ey
						dpx, dpy := c*dex-s*dey, s*dex+c*dey
						sum += gw[k] * h * (px*dpy - py*dpx) / 2
					}
				}
				area += sum
			} else {
				area += (cur.x*to.y - to.x*cur.y) / 2
			}
			cur = to
		case 5:
			closeSub()
			open = false
		}
	})
	if open {
		closeSub()
	}
	return area
}

var gaussX16 = []float64{-0.9894009349916499, -0.9445750230732326, -0.8656312023878318, -0.7554044083550030, -0.6178762444026438, -0.4580167776572274, -0.2816035507792589, -0.0950125098376374,
	0.0950125098376374, 0.2816035507792589, 0.4580167776572274, 0.6178762444026438, 0.7554044083550030, 0.8656312023878318, 0.9445750230732326, 0.9894009349916499}
var gaussW16 = []float64{0.0271524594117541, 0.0622535239386479, 0.0951585116824928, 0.1246289712555339, 0.1495959888165767, 0.1691565193950025, 0.1826034150449236, 0.1894506104550685,
	0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767, 0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541}

// ---- path text (SVG "d") ------------------------------------------------------------------------------------------

type dscan struct {
	s   string
	i   int
}

func (d *dscan) ws() {
	for d.i < len(d.s) {
		c := d.s[d.i]
		if c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == ',' {
			d.i++
		} else {
			return
		}
	}
}

func (d *dscan) wsOnly() {
	for d.i < len(d.s) && (d.s[d.i] == ' ' || d.s[d.i] == '\t' || d.s[d.i] == '\n' || d.s[d.i] == '\r' || d.s[d.i] == '\f') {
		d.i++
	}
}

// number reads one SVG number (sign, digits, fraction, exponent); "1.5.5" is two numbers.
func (d *dscan) number() (float64, bool) {
	d.ws()
	st := d.i
	i := d.i
	if i < len(d.s) && (d.s[i] == '+' || d.s[i] == '-') {
		i++
	}
	dig := 0
	for i < len(d.s) && d.s[i] >= '0' && d.s[i] <= '9' {
		i++
		dig++
	}
	if i < len(d.s) && d.s[i] == '.' {
		i++
		for i < len(d.s) && d.s[i] >= '0' && d.s[i] <= '9' {
			i++
			dig++
		}
	}
	if dig == 0 {
		return 0, false
	}
	if i < len(d.s) && (d.s[i] == 'e' || d.s[i] == 'E') {
		j := i + 1
		if j < len(d.s) && (d.s[j] == '+' || d.s[j] == '-') {
			j++
		}
		k := j
		for k < len(d.s) && d.s[k] >= '0' && d.s[k] <= '9' {
			k++
		}
		if k > j {
			i = k
		}
	}
	x, e := strconv.ParseFloat(d.s[st:i], 64)
	if e != nil || math.IsInf(x, 0) || math.IsNaN(x) {
		return 0, false
	}
	d.i = i
	return x, true
}

func (d *dscan) flag() (float64, bool) {
	d.ws()
	if d.i < len(d.s) && (d.s[d.i] == '0' || d.s[d.i] == '1') {
		f := float64(d.s[d.i] - '0')
		d.i++
		return f, true
	}
	return 0, false
}

// vecParsePath reads SVG path data. Every error names the position.
func vecParsePath(s string) []float64 {
	if len(s) > 32<<20 {
		fail("vector: path text too long")
	}
	d := &dscan{s: s}
	var out []float64
	var cur, start, lastC vpt
	var prev byte // previous command letter, for smooth reflections
	first := true
	need := func(n int) []float64 {
		v := make([]float64, n)
		for k := 0; k < n; k++ {
			x, ok := d.number()
			if !ok {
				fail("vector: path data: number expected at position %d", d.i)
			}
			v[k] = x
		}
		return v
	}
	d.ws()
	var cmd byte
	for {
		d.ws()
		if d.i >= len(d.s) {
			break
		}
		c := d.s[d.i]
		isLetter := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
		if isLetter {
			cmd = c
			d.i++
			if cmd == 'z' || cmd == 'Z' {
				if first {
					fail("vector: path data must start with a move (position %d)", d.i)
				}
				out = append(out, 5)
				cur = start
				prev = 'Z'
				continue
			}
		} else {
			// implicit repetition of the previous command; a move repeats as a line
			if cmd == 0 || cmd == 'z' || cmd == 'Z' {
				fail("vector: path data: unexpected %q at position %d", string(c), d.i)
			}
			if cmd == 'M' {
				cmd = 'L'
			} else if cmd == 'm' {
				cmd = 'l'
			}
		}
		if first && cmd != 'M' && cmd != 'm' {
			fail("vector: path data must start with a move (position %d)", d.i)
		}
		rel := cmd >= 'a'
		up := cmd
		if rel {
			up = cmd - 32
		}
		ox, oy := 0.0, 0.0
		if rel {
			ox, oy = cur.x, cur.y
		}
		switch up {
		case 'M':
			v := need(2)
			cur = vpt{v[0] + ox, v[1] + oy}
			if first && rel {
				cur = vpt{v[0], v[1]}
			}
			start = cur
			out = append(out, 0, cur.x, cur.y)
			first = false
		case 'L':
			v := need(2)
			cur = vpt{v[0] + ox, v[1] + oy}
			out = append(out, 1, cur.x, cur.y)
		case 'H':
			v := need(1)
			if rel {
				cur.x += v[0]
			} else {
				cur.x = v[0]
			}
			out = append(out, 1, cur.x, cur.y)
		case 'V':
			v := need(1)
			if rel {
				cur.y += v[0]
			} else {
				cur.y = v[0]
			}
			out = append(out, 1, cur.x, cur.y)
		case 'C', 'S':
			var c1 vpt
			var v []float64
			if up == 'C' {
				v = need(6)
				c1 = vpt{v[0] + ox, v[1] + oy}
				v = v[2:]
			} else {
				c1 = cur
				if prev == 'C' || prev == 'S' {
					c1 = vpt{2*cur.x - lastC.x, 2*cur.y - lastC.y}
				}
				v = need(4)
			}
			c2 := vpt{v[0] + ox, v[1] + oy}
			e := vpt{v[2] + ox, v[3] + oy}
			out = append(out, 3, c1.x, c1.y, c2.x, c2.y, e.x, e.y)
			lastC, cur = c2, e
		case 'Q', 'T':
			var q vpt
			var v []float64
			if up == 'Q' {
				v = need(4)
				q = vpt{v[0] + ox, v[1] + oy}
				v = v[2:]
			} else {
				q = cur
				if prev == 'Q' || prev == 'T' {
					q = vpt{2*cur.x - lastC.x, 2*cur.y - lastC.y}
				}
				v = need(2)
			}
			e := vpt{v[0] + ox, v[1] + oy}
			out = append(out, 2, q.x, q.y, e.x, e.y)
			lastC, cur = q, e
		case 'A':
			v := need(3)
			lf, ok1 := d.flag()
			sf, ok2 := d.flag()
			if !ok1 || !ok2 {
				fail("vector: path data: arc flag (0 or 1) expected at position %d", d.i)
			}
			e := need(2)
			cur = vpt{e[0] + ox, e[1] + oy}
			out = append(out, 4, v[0], v[1], v[2], lf, sf, cur.x, cur.y)
		default:
			fail("vector: path data: unknown command %q at position %d", string(cmd), d.i-1)
		}
		prev = up
		if len(out) > vecMaxCmds*8 {
			fail("vector: path too long")
		}
	}
	vecCheck(out)
	return out
}

func fmtNum(x float64) string {
	if x == 0 {
		return "0"
	}
	r := math.Round(x*1e6) / 1e6
	if r == 0 {
		return "0"
	}
	return strconv.FormatFloat(r, 'f', -1, 64)
}

func vecFormatPath(p []float64) string {
	var b strings.Builder
	vecWalk(p, func(op int, v []float64) {
		if b.Len() > 0 {
			b.WriteByte(' ')
		}
		b.WriteByte("MLQCAZ"[op])
		for j, x := range v {
			b.WriteByte(' ')
			if op == 4 && (j == 3 || j == 4) {
				b.WriteString(strconv.Itoa(int(x)))
			} else {
				b.WriteString(fmtNum(x))
			}
		}
	})
	return b.String()
}

// ---- dispatch -----------------------------------------------------------------------------------------------------

func vecPolyVal(subs []vsub) Val {
	var out []float64
	for _, s := range subs {
		out = append(out, float64(len(s.pts)), b2f(s.closed))
		for _, p := range s.pts {
			out = append(out, p.x, p.y)
		}
	}
	return Val{A: out, K: 1}
}

func vectorBuiltin(s string, a []Val) Val {
	switch s {
	case "vec_path_parse":
		return Val{A: vecParsePath(a[0].str()), K: 1}
	case "vec_path_format":
		p := a[0].arr()
		vecCheck(p)
		return stringval(vecFormatPath(p))
	case "vec_transform":
		p := a[0].arr()
		vecCheck(p)
		return Val{A: vecTransformPath(p, vecMatrix(a[1])), K: 1}
	case "vec_bounds":
		p := a[0].arr()
		vecCheck(p)
		q := vecTransformPath(p, vecMatrix(a[1]))
		b, ok := vecBounds(q)
		if !ok {
			fail("vector: the path is empty")
		}
		return Val{A: []float64{b.x0, b.y0, b.x1, b.y1}, K: 1}
	case "vec_flatten":
		p := a[0].arr()
		vecCheck(p)
		return vecPolyVal(vecFlattenM(p, vecMatrix(a[1]), vecTol(a[2])))
	case "vec_length":
		p := a[0].arr()
		vecCheck(p)
		var l float64
		for _, sb := range vecFlatten(p, vecTol(a[1])) {
			for i := 1; i < len(sb.pts); i++ {
				l += math.Hypot(sb.pts[i].x-sb.pts[i-1].x, sb.pts[i].y-sb.pts[i-1].y)
			}
			if sb.closed && len(sb.pts) > 1 {
				l += math.Hypot(sb.pts[0].x-sb.pts[len(sb.pts)-1].x, sb.pts[0].y-sb.pts[len(sb.pts)-1].y)
			}
		}
		return number(l)
	case "vec_area":
		p := a[0].arr()
		vecCheck(p)
		return number(vecArea(vecTransformPath(p, vecMatrix(a[1]))))
	case "vec_stroke":
		return vecStrokeBuiltin(a)
	case "vec_fill":
		return vecFillBuiltin(a)
	case "vec_mask":
		return vecMaskBuiltin(a)
	case "vec_bool":
		return vecBoolBuiltin(a)
	case "vec_svg_read":
		return vecSVGRead(a[0].str())
	case "vec_svg_write":
		return vecSVGWrite(a[0])
	}
	fail("unknown studio builtin %s", s)
	return Val{}
}
