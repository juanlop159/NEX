package main

// Strokes. The outline of a stroke is built as the union of simple convex pieces, each a positively oriented
// polygon: one rectangle per segment, one wedge per join, one half disc or square per cap. Filled with the
// non-zero rule the union is exact, whatever the path does to itself (the rectangles overlap on the inner side of a
// turn and the rule takes care of it). Curves are flattened first; inside a curve the joins are round, so a curve
// is offset smoothly; at the vertices of the original path the requested join is used.

import "math"

type vstroker struct {
	h      float64 // half width
	join   int     // 0 miter, 1 round, 2 bevel
	cap    int     // 0 butt, 1 round, 2 square
	miter  float64
	step   float64 // angle step for round pieces
	out    []float64
	points int
}

func (s *vstroker) poly(p []vpt) {
	if len(p) < 3 {
		return
	}
	var a float64
	for i := range p {
		j := (i + 1) % len(p)
		a += p[i].x*p[j].y - p[j].x*p[i].y
	}
	if a == 0 {
		return
	}
	s.points += len(p)
	if s.points > vecMaxPoints {
		fail("vector: the stroke needs more than %d points; raise the tolerance or simplify the path", vecMaxPoints)
	}
	if a > 0 {
		for i, q := range p {
			op := 1.0
			if i == 0 {
				op = 0
			}
			s.out = append(s.out, op, q.x, q.y)
		}
	} else {
		for i := len(p) - 1; i >= 0; i-- {
			op := 1.0
			if i == len(p)-1 {
				op = 0
			}
			s.out = append(s.out, op, p[i].x, p[i].y)
		}
	}
	s.out = append(s.out, 5)
}

func unit(a, b vpt) vpt {
	dx, dy := b.x-a.x, b.y-a.y
	l := math.Hypot(dx, dy)
	return vpt{dx / l, dy / l}
}

func (s *vstroker) segment(a, b vpt, d vpt) {
	nx, ny := -d.y*s.h, d.x*s.h
	s.poly([]vpt{{a.x + nx, a.y + ny}, {b.x + nx, b.y + ny}, {b.x - nx, b.y - ny}, {a.x - nx, a.y - ny}})
}

// arcPoints returns points on the circle of radius h around c from angle a0 turning by da (signed), end points included.
func (s *vstroker) arcPoints(c vpt, a0, da float64, min int) []vpt {
	n := int(math.Ceil(math.Abs(da) / s.step))
	if n < min {
		n = min
	}
	pts := make([]vpt, 0, n+1)
	for i := 0; i <= n; i++ {
		a := a0 + da*float64(i)/float64(n)
		pts = append(pts, vpt{c.x + s.h*math.Cos(a), c.y + s.h*math.Sin(a)})
	}
	return pts
}

func (s *vstroker) disc(c vpt) {
	n := int(math.Ceil(2 * math.Pi / s.step))
	if n < 8 {
		n = 8
	}
	pts := make([]vpt, 0, n)
	for i := 0; i < n; i++ {
		a := 2 * math.Pi * float64(i) / float64(n)
		pts = append(pts, vpt{c.x + s.h*math.Cos(a), c.y + s.h*math.Sin(a)})
	}
	s.poly(pts)
}

// joinAt adds the wedge that closes the outer side of the turn from direction d0 to d1 at v.
func (s *vstroker) joinAt(v vpt, d0, d1 vpt, kind int) {
	cross := d0.x*d1.y - d0.y*d1.x
	dot := d0.x*d1.x + d0.y*d1.y
	if math.Abs(cross) < 1e-15 && dot > 0 {
		return // straight on
	}
	if math.Abs(cross) < 1e-15 && dot < 0 { // doubling back
		if kind == 1 {
			s.disc(v)
		}
		return
	}
	sg := 1.0
	if cross > 0 {
		sg = -1
	}
	n0 := vpt{-d0.y * s.h * sg, d0.x * s.h * sg}
	n1 := vpt{-d1.y * s.h * sg, d1.x * s.h * sg}
	a := vpt{v.x + n0.x, v.y + n0.y}
	b := vpt{v.x + n1.x, v.y + n1.y}
	switch kind {
	case 1: // round
		a0 := math.Atan2(n0.y, n0.x)
		a1 := math.Atan2(n1.y, n1.x)
		da := a1 - a0
		for da > math.Pi {
			da -= 2 * math.Pi
		}
		for da < -math.Pi {
			da += 2 * math.Pi
		}
		pts := s.arcPoints(v, a0, da, 1)
		s.poly(append([]vpt{v}, pts...))
	case 0: // miter, falling back to bevel past the limit
		ratio := 1 / math.Sqrt((1+dot)/2)
		if ratio <= s.miter {
			k := 1 / (1 + dot)
			m := vpt{v.x + (n0.x+n1.x)*k, v.y + (n0.y+n1.y)*k}
			s.poly([]vpt{v, a, m, b})
			return
		}
		s.poly([]vpt{v, a, b})
	default: // bevel
		s.poly([]vpt{v, a, b})
	}
}

// capAt adds the cap at p; u is the outward unit direction.
func (s *vstroker) capAt(p vpt, u vpt) {
	nx, ny := -u.y*s.h, u.x*s.h
	switch s.cap {
	case 1:
		a0 := math.Atan2(ny, nx)
		s.poly(s.arcPoints(p, a0, -math.Pi, 2))
	case 2:
		hx, hy := u.x*s.h, u.y*s.h
		s.poly([]vpt{{p.x + nx, p.y + ny}, {p.x + nx + hx, p.y + ny + hy}, {p.x - nx + hx, p.y - ny + hy}, {p.x - nx, p.y - ny}})
	}
}

// piece strokes one open polyline or a closed ring. zdir is the direction of a zero-length piece.
func (s *vstroker) piece(pts []vpt, corner []bool, closed bool, zero bool, zdir vpt) {
	n := len(pts)
	if n == 0 {
		return
	}
	if n > 1 { // repeated points carry no direction
		np := make([]vpt, 0, n)
		nc := make([]bool, 0, n)
		for i, p := range pts {
			if len(np) > 0 && np[len(np)-1] == p {
				continue
			}
			np = append(np, p)
			nc = append(nc, len(corner) > i && corner[i] || len(corner) <= i)
		}
		pts, corner, n = np, nc, len(np)
	}
	if n == 1 {
		if !closed && !zero {
			return // a lone move draws nothing
		}
		switch s.cap {
		case 1:
			s.disc(pts[0])
		case 2:
			if zdir == (vpt{}) {
				zdir = vpt{1, 0}
			}
			nx, ny := -zdir.y*s.h, zdir.x*s.h
			hx, hy := zdir.x*s.h, zdir.y*s.h
			p := pts[0]
			s.poly([]vpt{{p.x + nx - hx, p.y + ny - hy}, {p.x + nx + hx, p.y + ny + hy}, {p.x - nx + hx, p.y - ny + hy}, {p.x - nx - hx, p.y - ny - hy}})
		}
		return
	}
	segs := n - 1
	if closed {
		segs = n
	}
	dirs := make([]vpt, segs)
	for i := 0; i < segs; i++ {
		a, b := pts[i], pts[(i+1)%n]
		dirs[i] = unit(a, b)
		s.segment(a, b, dirs[i])
	}
	joinKind := func(v int) int {
		if len(corner) > v && !corner[v] {
			return 1
		}
		return s.join
	}
	if closed {
		for v := 0; v < n; v++ {
			s.joinAt(pts[v], dirs[(v+n-1)%n], dirs[v], joinKind(v))
		}
		return
	}
	for v := 1; v < n-1; v++ {
		s.joinAt(pts[v], dirs[v-1], dirs[v], joinKind(v))
	}
	s.capAt(pts[0], vpt{-dirs[0].x, -dirs[0].y})
	s.capAt(pts[n-1], dirs[segs-1])
}

// vdpiece is one "on" stretch of a dashed subpath.
type vdpiece struct {
	pts     []vpt
	corner  []bool
	zero    bool
	zdir    vpt
	atStart bool // begins at distance 0 of the subpath
	atEnd   bool // ends at the end of the subpath
}

// vecDash splits a flattened subpath into the "on" pieces of the pattern. On a closed subpath whose first and last
// pieces meet at the start point they are returned as one piece (joined there, like Skia and Cairo do), and a dash that
// covers the whole ring comes back as a closed ring.
func vecDash(sb vsub, pat []float64, off float64) (pieces []vdpiece, ring bool) {
	pts, cor := sb.pts, sb.corner
	if sb.closed && len(pts) > 1 {
		pts = append(append([]vpt{}, pts...), pts[0])
		cor = append(append([]bool{}, cor...), true)
	}
	if len(pts) < 2 {
		return nil, false
	}
	var sum float64
	for _, x := range pat {
		sum += x
	}
	// the state at distance 0: the interval we have just entered and how far into it we are
	off = math.Mod(off, sum)
	if off < 0 {
		off += sum
	}
	idx := 0
	for !(off < pat[idx] || (pat[idx] == 0 && off == 0)) {
		off -= pat[idx]
		idx = (idx + 1) % len(pat)
	}
	remain := pat[idx] - off // length left in the current interval
	on := idx%2 == 0
	var curP []vpt
	var curC []bool
	curStart := false
	flush := func(zero bool, zdir vpt, atEnd bool) {
		if len(curP) > 0 {
			pieces = append(pieces, vdpiece{curP, curC, zero, zdir, curStart, atEnd})
		}
		curP, curC, curStart = nil, nil, false
	}
	if on {
		curP, curC, curStart = []vpt{pts[0]}, []bool{true}, true
	}
	count := 0
	for i := 0; i+1 < len(pts); i++ {
		a, b := pts[i], pts[i+1]
		l := math.Hypot(b.x-a.x, b.y-a.y)
		d := vpt{(b.x - a.x) / l, (b.y - a.y) / l}
		pos := 0.0
		for l-pos > remain {
			pos += remain
			q := vpt{a.x + d.x*pos, a.y + d.y*pos}
			if on {
				curP = append(curP, q)
				curC = append(curC, true)
				zero := len(curP) == 2 && curP[0] == curP[1]
				if zero {
					curP = curP[:1]
					curC = curC[:1]
				}
				flush(zero, d, false)
			} else {
				curP, curC, curStart = []vpt{q}, []bool{true}, false
			}
			on = !on
			idx = (idx + 1) % len(pat)
			remain = pat[idx]
			count++
			if count > 2000000 {
				fail("vector: more than 2000000 dashes; use a longer dash pattern")
			}
		}
		remain -= l - pos
		if on {
			curP = append(curP, b)
			curC = append(curC, cor[i+1])
		}
	}
	if on {
		flush(false, vpt{}, true)
	}
	if sb.closed && len(pieces) > 0 {
		first, last := &pieces[0], &pieces[len(pieces)-1]
		if first.atStart && last.atEnd {
			if len(pieces) == 1 {
				// one dash all the way round: a closed ring (its last point repeats the first)
				n := len(first.pts)
				if n > 1 && first.pts[n-1] == first.pts[0] {
					first.pts, first.corner = first.pts[:n-1], first.corner[:n-1]
				}
				return pieces, true
			}
			merged := vdpiece{pts: append(append([]vpt{}, last.pts...), first.pts[1:]...),
				corner: append(append([]bool{}, last.corner...), first.corner[1:]...)}
			pieces = append([]vdpiece{merged}, pieces[1:len(pieces)-1]...)
		}
	}
	return pieces, false
}

func vecStrokeBuiltin(a []Val) Val {
	p := a[0].arr()
	vecCheck(p)
	m := vecMatrix(a[1])
	width := vecArgNum(a[2], "stroke width", 0, 1e7)
	join, cap := a[3].int(), a[4].int()
	if join < 0 || join > 2 {
		fail("vector: join must be 0 (miter), 1 (round) or 2 (bevel)")
	}
	if cap < 0 || cap > 2 {
		fail("vector: cap must be 0 (butt), 1 (round) or 2 (square)")
	}
	miter := vecArgNum(a[5], "miter limit", 1, 1e6)
	dashes := a[6].arr()
	doff := vecArgNum(a[7], "dash offset", -1e9, 1e9)
	tol := vecTol(a[8])
	if len(dashes) > 1024 {
		fail("vector: at most 1024 dash lengths")
	}
	var pat []float64
	if len(dashes) > 0 {
		var sum float64
		for _, x := range dashes {
			if math.IsNaN(x) || math.IsInf(x, 0) || x < 0 || x > 1e9 {
				fail("vector: dash lengths must be finite and not negative")
			}
			sum += x
		}
		if !(sum > 0) {
			fail("vector: the dash pattern adds up to zero length")
		}
		pat = append(pat, dashes...)
		if len(pat)%2 == 1 {
			pat = append(pat, dashes...)
		}
	}
	sc := m.maxScale()
	if width == 0 || len(p) == 0 || !(sc > 1e-12) {
		return Val{A: []float64{}, K: 1}
	}
	tu := tol / sc
	s := &vstroker{h: width / 2, join: join, cap: cap, miter: miter}
	if tu >= s.h {
		s.step = math.Pi / 2
	} else {
		s.step = 2 * math.Acos(1-tu/s.h)
		if s.step > math.Pi/2 {
			s.step = math.Pi / 2
		}
		if s.step < 1e-4 {
			s.step = 1e-4
		}
	}
	for _, sb := range vecFlatten(p, tu) {
		if pat == nil {
			s.piece(sb.pts, sb.corner, sb.closed, sb.zero, vpt{})
			continue
		}
		pieces, ring := vecDash(sb, pat, doff)
		for _, pc := range pieces {
			s.piece(pc.pts, pc.corner, ring, pc.zero, pc.zdir)
		}
	}
	out := vecTransformPath(s.out, m)
	return Val{A: out, K: 1}
}
