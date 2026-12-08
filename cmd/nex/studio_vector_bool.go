package main

// Boolean operations on regions (union, intersection, difference, exclusive or).
//
// Both operands are flattened to polygons and snapped to an integer grid, so every predicate below is exact integer
// arithmetic. All crossings and touchings between edges are found and the edges are cut there (repeating, because a cut
// point is rounded to the grid and can create a new crossing). With no two edges crossing except at shared vertices, the
// plane splits into horizontal slabs between consecutive vertex heights; inside a slab the edges are ordered left to
// right, and walking them keeps a winding number per operand. An edge piece is on the boundary of the result when the
// result is "inside" on one side and not on the other, and horizontal boundary pieces come from comparing the slab above
// a line with the slab below. The boundary pieces form closed loops (interior on one fixed side), which are joined
// vertex to vertex and stripped of collinear vertices. The result holds line segments only: curves were flattened.

import (
	"math"
	"sort"
)

const vecBoolMaxSegs = 60000

type bseg struct {
	ax, ay, bx, by int64 // a != b, a.y <= b.y
	tag            int   // 0 operand A, 1 operand B
	d              int   // +1 if the original edge ran with increasing y, -1 otherwise
}

type bpt struct{ x, y int64 }

func borient(ax, ay, bx, by, cx, cy int64) int {
	v := (bx-ax)*(cy-ay) - (by-ay)*(cx-ax)
	if v > 0 {
		return 1
	}
	if v < 0 {
		return -1
	}
	return 0
}

func bonSeg(ax, ay, bx, by, px, py int64) bool { // p collinear with ab: is it strictly between a and b?
	if ax != bx {
		lo, hi := ax, bx
		if lo > hi {
			lo, hi = hi, lo
		}
		return px > lo && px < hi
	}
	lo, hi := ay, by
	if lo > hi {
		lo, hi = hi, lo
	}
	return py > lo && py < hi
}

// bsplit finds every crossing and touching and returns the segments cut at them; changed reports if anything was cut.
func bsplit(segs []bseg, q float64) ([]bseg, bool) {
	n := len(segs)
	splits := make([][]bpt, n)
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool { return segs[order[i]].ay < segs[order[j]].ay })
	var active []int
	any := false
	for _, i := range order {
		a := &segs[i]
		k := 0
		for _, j := range active {
			if segs[j].by >= a.ay {
				active[k] = j
				k++
			}
		}
		active = active[:k]
		for _, j := range active {
			b := &segs[j]
			// bounding boxes
			if math.Max(float64(a.ax), float64(a.bx)) < math.Min(float64(b.ax), float64(b.bx)) ||
				math.Max(float64(b.ax), float64(b.bx)) < math.Min(float64(a.ax), float64(a.bx)) {
				continue
			}
			o1 := borient(a.ax, a.ay, a.bx, a.by, b.ax, b.ay)
			o2 := borient(a.ax, a.ay, a.bx, a.by, b.bx, b.by)
			o3 := borient(b.ax, b.ay, b.bx, b.by, a.ax, a.ay)
			o4 := borient(b.ax, b.ay, b.bx, b.by, a.bx, a.by)
			if o1*o2 < 0 && o3*o4 < 0 {
				// proper crossing: intersection point rounded to the grid
				dx1, dy1 := float64(a.bx-a.ax), float64(a.by-a.ay)
				dx2, dy2 := float64(b.bx-b.ax), float64(b.by-b.ay)
				den := dx1*dy2 - dy1*dx2
				t := (float64(b.ax-a.ax)*dy2 - float64(b.ay-a.ay)*dx2) / den
				p := bpt{int64(math.Round(float64(a.ax) + t*dx1)), int64(math.Round(float64(a.ay) + t*dy1))}
				splits[i] = append(splits[i], p)
				splits[j] = append(splits[j], p)
				any = true
				continue
			}
			if o1 == 0 && bonSeg(a.ax, a.ay, a.bx, a.by, b.ax, b.ay) {
				splits[i] = append(splits[i], bpt{b.ax, b.ay})
				any = true
			}
			if o2 == 0 && bonSeg(a.ax, a.ay, a.bx, a.by, b.bx, b.by) {
				splits[i] = append(splits[i], bpt{b.bx, b.by})
				any = true
			}
			if o3 == 0 && bonSeg(b.ax, b.ay, b.bx, b.by, a.ax, a.ay) {
				splits[j] = append(splits[j], bpt{a.ax, a.ay})
				any = true
			}
			if o4 == 0 && bonSeg(b.ax, b.ay, b.bx, b.by, a.bx, a.by) {
				splits[j] = append(splits[j], bpt{a.bx, a.by})
				any = true
			}
		}
		active = append(active, i)
	}
	if !any {
		return segs, false
	}
	var out []bseg
	for i, s := range segs {
		if len(splits[i]) == 0 {
			out = append(out, s)
			continue
		}
		pts := append([]bpt{{s.ax, s.ay}}, splits[i]...)
		pts = append(pts, bpt{s.bx, s.by})
		// order along the segment
		dx, dy := float64(s.bx-s.ax), float64(s.by-s.ay)
		sort.Slice(pts[1:len(pts)-1], func(x, y int) bool {
			p, r := pts[1+x], pts[1+y]
			return float64(p.x-s.ax)*dx+float64(p.y-s.ay)*dy < float64(r.x-s.ax)*dx+float64(r.y-s.ay)*dy
		})
		for k := 0; k+1 < len(pts); k++ {
			p, r := pts[k], pts[k+1]
			if p == r {
				continue
			}
			ns := bseg{p.x, p.y, r.x, r.y, s.tag, s.d}
			if ns.ay == ns.by {
				continue
			}
			out = append(out, ns)
		}
		if len(out) > vecBoolMaxSegs*8 {
			fail("vector: the boolean operation produced too many edges")
		}
	}
	return out, true
}

func bxAt(s *bseg, y int64) float64 {
	if y == s.ay {
		return float64(s.ax)
	}
	if y == s.by {
		return float64(s.bx)
	}
	return float64(s.ax) + float64(y-s.ay)*float64(s.bx-s.ax)/float64(s.by-s.ay)
}

type binterval struct{ l, r float64 }

func vecBoolBuiltin(a []Val) Val {
	pa, pb := a[0].arr(), a[2].arr()
	vecCheck(pa)
	vecCheck(pb)
	ra, rb := a[1].int(), a[3].int()
	op := a[4].int()
	if (ra != 0 && ra != 1) || (rb != 0 && rb != 1) {
		fail("vector: fill rule must be 0 (non-zero) or 1 (even-odd)")
	}
	if op < 0 || op > 3 {
		fail("vector: boolean operation must be 0 union, 1 intersection, 2 difference, 3 exclusive or")
	}
	tol := vecTol(a[5])
	subsA := vecFlatten(pa, tol)
	subsB := vecFlatten(pb, tol)
	// scale of the grid
	maxabs := 0.0
	for _, set := range [][]vsub{subsA, subsB} {
		for _, s := range set {
			for _, p := range s.pts {
				maxabs = math.Max(maxabs, math.Max(math.Abs(p.x), math.Abs(p.y)))
			}
		}
	}
	if maxabs == 0 {
		return Val{A: []float64{}, K: 1}
	}
	if maxabs > 1e7 {
		fail("vector: boolean operations need coordinates within 1e7")
	}
	q := math.Exp2(math.Ceil(math.Log2(maxabs)) - 27)
	snap := func(p vpt) (int64, int64) { return int64(math.Round(p.x / q)), int64(math.Round(p.y / q)) }
	var segs []bseg
	add := func(p, r vpt, tag int) {
		x0, y0 := snap(p)
		x1, y1 := snap(r)
		if x0 == x1 && y0 == y1 {
			return
		}
		if y0 == y1 {
			return // horizontal edges carry no winding; the slabs recover them
		}
		s := bseg{x0, y0, x1, y1, tag, 1}
		if y0 > y1 {
			s = bseg{x1, y1, x0, y0, tag, -1}
		}
		segs = append(segs, s)
	}
	for tag, set := range [][]vsub{subsA, subsB} {
		for _, s := range set {
			n := len(s.pts)
			if n < 2 {
				continue
			}
			for i := 0; i < n; i++ {
				add(s.pts[i], s.pts[(i+1)%n], tag)
			}
		}
	}
	if len(segs) > vecBoolMaxSegs {
		fail("vector: more than %d edges for a boolean operation; raise the tolerance", vecBoolMaxSegs)
	}
	for round := 0; round < 6; round++ {
		var changed bool
		segs, changed = bsplit(segs, q)
		if !changed {
			break
		}
		if len(segs) > vecBoolMaxSegs*8 {
			fail("vector: the boolean operation produced too many edges")
		}
	}
	// slabs
	ysSet := map[int64]struct{}{}
	for _, s := range segs {
		ysSet[s.ay] = struct{}{}
		ysSet[s.by] = struct{}{}
	}
	ys := make([]int64, 0, len(ysSet))
	for y := range ysSet {
		ys = append(ys, y)
	}
	sort.Slice(ys, func(i, j int) bool { return ys[i] < ys[j] })
	sort.Slice(segs, func(i, j int) bool { return segs[i].ay < segs[j].ay })
	fill := func(tag, w int) bool {
		r := ra
		if tag == 1 {
			r = rb
		}
		if r == 0 {
			return w != 0
		}
		return w&1 != 0
	}
	inside := func(wa, wb int) bool {
		x, y := fill(0, wa), fill(1, wb)
		switch op {
		case 0:
			return x || y
		case 1:
			return x && y
		case 2:
			return x && !y
		}
		return x != y
	}
	type dedge struct{ from, to bpt }
	var edges []dedge
	var active []int
	next := 0
	// intervals filled along the line y = ys[k], as seen from the slab above (k-1) and below (k)
	var above []binterval
	for k := 0; k < len(ys); k++ {
		y := ys[k]
		// the slab below the line: edges with ay <= y < by
		k2 := 0
		for _, i := range active {
			if segs[i].by > y {
				active[k2] = i
				k2++
			}
		}
		active = active[:k2]
		for next < len(segs) && segs[next].ay <= y {
			if segs[next].by > y {
				active = append(active, next)
			}
			next++
		}
		var below, aboveNext []binterval
		if k+1 < len(ys) && len(active) > 0 {
			yn := ys[k+1]
			ymid := (float64(y) + float64(yn)) / 2
			type ae struct {
				i int
				x float64
			}
			ord := make([]ae, 0, len(active))
			for _, i := range active {
				s := &segs[i]
				ord = append(ord, ae{i, float64(s.ax) + (ymid-float64(s.ay))*float64(s.bx-s.ax)/float64(s.by-s.ay)})
			}
			sort.Slice(ord, func(i, j int) bool { return ord[i].x < ord[j].x })
			wa, wb := 0, 0
			var startT, startB float64
			in := false
			for _, e := range ord {
				s := &segs[e.i]
				l := inside(wa, wb)
				if s.tag == 0 {
					wa += s.d
				} else {
					wb += s.d
				}
				r := inside(wa, wb)
				if l != r {
					// the piece of this edge inside the slab, directed so that the interior is on the +x side
					pt := func(yy int64) bpt {
						if yy == s.ay {
							return bpt{s.ax, s.ay}
						}
						if yy == s.by {
							return bpt{s.bx, s.by}
						}
						return bpt{int64(math.Round(bxAt(s, yy))), yy}
					}
					pa, pb := pt(y), pt(yn)
					if r { // interior to the right: walk downward
						edges = append(edges, dedge{pa, pb})
					} else {
						edges = append(edges, dedge{pb, pa})
					}
				}
				xt, xb := bxAt(s, y), bxAt(s, yn)
				if r && !in {
					startT, startB = xt, xb
					in = true
				} else if !r && in {
					below = append(below, binterval{startT, xt})
					aboveNext = append(aboveNext, binterval{startB, xb})
					in = false
				}
			}
		}
		// horizontal boundary at y: compare `above` (slab k-1 at y) and `below`
		for _, h := range horizontalPieces(above, below) {
			xa, xb := int64(math.Round(h.l)), int64(math.Round(h.r))
			if xa == xb {
				continue
			}
			if h.topEdge { // interior below: traversed leftward
				edges = append(edges, dedge{bpt{xb, y}, bpt{xa, y}})
			} else {
				edges = append(edges, dedge{bpt{xa, y}, bpt{xb, y}})
			}
		}
		above = aboveNext
	}
	// cancel opposite pairs, then chain
	type key struct{ a, b bpt }
	count := map[key]int{}
	for _, e := range edges {
		k := key{e.from, e.to}
		rk := key{e.to, e.from}
		if count[rk] > 0 {
			count[rk]--
			continue
		}
		count[k]++
	}
	out := map[bpt][]bpt{}
	var starts []bpt
	for k, c := range count {
		for i := 0; i < c; i++ {
			if len(out[k.a]) == 0 {
				starts = append(starts, k.a)
			}
			out[k.a] = append(out[k.a], k.b)
		}
	}
	sort.Slice(starts, func(i, j int) bool {
		if starts[i].y != starts[j].y {
			return starts[i].y < starts[j].y
		}
		return starts[i].x < starts[j].x
	})
	for _, v := range out {
		sort.Slice(v, func(i, j int) bool {
			if v[i].y != v[j].y {
				return v[i].y < v[j].y
			}
			return v[i].x < v[j].x
		})
	}
	var res []float64
	pts := 0
	for _, s0 := range starts {
		for len(out[s0]) > 0 {
			loop := []bpt{s0}
			cur := s0
			for {
				nx := out[cur]
				if len(nx) == 0 {
					break // an open chain cannot happen with a consistent boundary; drop it defensively
				}
				to := nx[0]
				out[cur] = nx[1:]
				if to == s0 {
					break
				}
				loop = append(loop, to)
				cur = to
				if len(loop) > len(edges)+2 {
					fail("vector: boolean boundary did not close")
				}
			}
			loop = bsimplify(loop)
			if len(loop) < 3 {
				continue
			}
			// emitted with the orientation of an SVG circle (positive shoelace area for an outer boundary)
			for i := range loop {
				p := loop[len(loop)-1-i]
				op := 1.0
				if i == 0 {
					op = 0
				}
				res = append(res, op, float64(p.x)*q, float64(p.y)*q)
			}
			res = append(res, 5)
			pts += len(loop)
			if pts > vecMaxPoints {
				fail("vector: boolean result too large")
			}
		}
	}
	if res == nil {
		res = []float64{}
	}
	return Val{A: res, K: 1}
}

type bpiece struct {
	l, r    float64
	topEdge bool
}

// horizontalPieces compares the intervals filled above a line with those filled below it and returns the stretches where
// exactly one side is filled: interior below only is a top edge, interior above only is a bottom edge.
func horizontalPieces(above, below []binterval) []bpiece {
	if len(above) == 0 && len(below) == 0 {
		return nil
	}
	xs := make([]float64, 0, 2*(len(above)+len(below)))
	for _, v := range above {
		xs = append(xs, v.l, v.r)
	}
	for _, v := range below {
		xs = append(xs, v.l, v.r)
	}
	sort.Float64s(xs)
	ia, ib := 0, 0
	has := func(iv []binterval, p *int, x float64) bool {
		for *p < len(iv) && iv[*p].r <= x {
			*p++
		}
		return *p < len(iv) && x > iv[*p].l && x < iv[*p].r
	}
	var out []bpiece
	for i := 0; i+1 < len(xs); i++ {
		l, r := xs[i], xs[i+1]
		if !(r > l) {
			continue
		}
		m := (l + r) / 2
		a, b := has(above, &ia, m), has(below, &ib, m)
		if a == b {
			continue
		}
		if n := len(out); n > 0 && out[n-1].r == l && out[n-1].topEdge == b {
			out[n-1].r = r
			continue
		}
		out = append(out, bpiece{l, r, b})
	}
	return out
}

// bsimplify removes repeated vertices and vertices within one grid unit of the straight line between their neighbours
// (the cuts at slab boundaries leave such rounding kinks), and spikes that go out and come back.
func bsimplify(p []bpt) []bpt {
	for changed := true; changed && len(p) >= 3; {
		changed = false
		out := p[:0:0]
		n := len(p)
		for i := 0; i < n; i++ {
			a, b, c := p[(i+n-1)%n], p[i], p[(i+1)%n]
			if len(out) > 0 {
				a = out[len(out)-1]
			}
			if b == a {
				changed = true
				continue
			}
			cross := float64((b.x-a.x)*(c.y-a.y) - (b.y-a.y)*(c.x-a.x))
			ln := math.Hypot(float64(c.x-a.x), float64(c.y-a.y))
			dot := (b.x-a.x)*(c.x-b.x) + (b.y-a.y)*(c.y-b.y)
			if (math.Abs(cross) <= ln && dot > 0) || (c == a) {
				changed = true
				continue
			}
			out = append(out, b)
		}
		p = out
	}
	return p
}
