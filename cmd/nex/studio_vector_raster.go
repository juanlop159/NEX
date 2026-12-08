package main

// Exact-coverage rasteriser.
//
// The coverage of a pixel is the area of the pixel that the filled region occupies, computed exactly (to floating
// point), not sampled. For one pixel row the edges are clipped to the row and cut at pixel boundaries; each pixel then
// holds a few straight pieces inside its unit box. Whatever lies to the left of the box is replaced by a vertical
// "base" piece on its left side (the winding number is the signed number of edges crossed by a ray to the left).
// Inside the box the pieces are cut at every height where two of them cross; between two consecutive heights their
// order from left to right is fixed, the filled length at each height is a straight line, and the trapezoid rule
// integrates it exactly. The fill rule (non-zero or even-odd) is applied to the running winding number, so
// overlapping, self-intersecting and opposite-wound shapes are handled by the rule itself, not by a clamp on a
// signed area.

import (
	"math"
	"runtime"
	"sort"
	"sync"
)

const vecChunkRows = 8

// vecMaxPixelPieces bounds the straight pieces inside one pixel (they are compared in pairs): a stroke or a flattening whose
// tolerance is far finer than the pixel piles tens of thousands of them in one pixel and would not finish.
const vecMaxPixelPieces = 3000

// vecFillTol is the flatness tolerance (device pixels) of paths that are filled: curves are flattened to within
// 0.0002 pixel of the true curve before their coverage is computed.
const vecFillTol = 2e-4

type vedge struct {
	x0, y0, x1, y1 float64 // y0 < y1
	d              int8   // +1 when the original edge went down (y increasing), -1 up
}

type vpiece struct {
	px             int32
	x0, y0, x1, y1 float64 // local to the pixel box, y0 < y1
	w              int8
}

type vlp struct { // a piece inside one pixel, local coordinates
	x0, y0, x1, y1, sl float64
	w                  int
}

func vecEdges(subs []vsub, h int) []vedge {
	var es []vedge
	add := func(a, b vpt) {
		if a.y == b.y {
			return
		}
		e := vedge{a.x, a.y, b.x, b.y, 1}
		if a.y > b.y {
			e = vedge{b.x, b.y, a.x, a.y, -1}
		}
		if e.y1 <= 0 || e.y0 >= float64(h) {
			return
		}
		es = append(es, e)
	}
	for _, s := range subs {
		n := len(s.pts)
		if n < 2 {
			continue
		}
		for i := 0; i+1 < n; i++ {
			add(s.pts[i], s.pts[i+1])
		}
		add(s.pts[n-1], s.pts[0])
	}
	return es
}

type vworker struct {
	w      int
	rule   int
	pieces []vpiece
	events []vev
	base   []vseg
	dirty  bool
	lps    []vlp
	ys     []float64
	ord    []int
	xm     []float64
}

type vev struct {
	y float64
	d int
}

type vseg struct {
	y0, y1 float64
	w      int
}

func (k *vworker) filled(w int) bool {
	if k.rule == 0 {
		return w != 0
	}
	return w&1 != 0
}

func (k *vworker) rebuildBase() {
	k.base = k.base[:0]
	if len(k.events) == 0 {
		k.dirty = false
		return
	}
	sort.Slice(k.events, func(i, j int) bool { return k.events[i].y < k.events[j].y })
	// merge events at equal y, then sweep
	cum := 0
	prevY := 0.0
	i := 0
	for i < len(k.events) {
		y := k.events[i].y
		if cum != 0 && y > prevY {
			k.base = append(k.base, vseg{prevY, y, cum})
		}
		for i < len(k.events) && k.events[i].y == y {
			cum += k.events[i].d
			i++
		}
		prevY = y
	}
	k.dirty = false
}

// addBase records a piece that is now to the left of the following pixels of the row.
func (k *vworker) addBase(y0, y1 float64, d int) {
	k.events = append(k.events, vev{y0, d}, vev{y1, -d})
	k.dirty = true
}

// pixelCoverage integrates the filled area of one pixel box exactly.
func (k *vworker) pixelCoverage(pcs []vpiece) float64 {
	if k.dirty {
		k.rebuildBase()
	}
	if len(pcs)+len(k.base) > vecMaxPixelPieces {
		fail("vector: more than %d edge pieces inside one pixel; the tolerance is too fine for the size of the shape, raise it", vecMaxPixelPieces)
	}
	if len(pcs) == 1 && len(k.base) == 0 {
		p := pcs[0]
		// one edge, nothing to its left: the filled part is everything right of it, over its own height
		c := (p.y1 - p.y0) * (1 - (p.x0+p.x1)/2)
		return clampUnit(c)
	}
	lps := k.lps[:0]
	for _, p := range pcs {
		lps = append(lps, vlp{p.x0, p.y0, p.x1, p.y1, (p.x1 - p.x0) / (p.y1 - p.y0), int(p.w)})
	}
	for _, s := range k.base {
		lps = append(lps, vlp{0, s.y0, 0, s.y1, 0, s.w})
	}
	k.lps = lps
	n := len(lps)
	ys := k.ys[:0]
	ys = append(ys, 0, 1)
	for i := 0; i < n; i++ {
		ys = append(ys, lps[i].y0, lps[i].y1)
	}
	for i := 0; i < n; i++ {
		a := &lps[i]
		for j := i + 1; j < n; j++ {
			b := &lps[j]
			lo, hi := math.Max(a.y0, b.y0), math.Min(a.y1, b.y1)
			if !(hi > lo) || a.sl == b.sl {
				continue
			}
			// x_a(y) - x_b(y) = 0
			d := (b.x0 + (a.y0-b.y0)*b.sl) - a.x0
			y := a.y0 + d/(a.sl-b.sl)
			if y > lo && y < hi {
				ys = append(ys, y)
			}
		}
	}
	sort.Float64s(ys)
	k.ys = ys
	if cap(k.ord) < n {
		k.ord = make([]int, n)
		k.xm = make([]float64, n)
	}
	var total float64
	for t := 0; t+1 < len(ys); t++ {
		ya, yb := ys[t], ys[t+1]
		if !(yb > ya) || yb <= 0 || ya >= 1 {
			continue
		}
		mid := (ya + yb) / 2
		ord := k.ord[:0]
		for i := 0; i < n; i++ {
			if lps[i].y0 <= mid && mid <= lps[i].y1 {
				ord = append(ord, i)
				k.xm[i] = lps[i].x0 + (mid-lps[i].y0)*lps[i].sl
			}
		}
		if len(ord) == 0 {
			continue
		}
		// insertion sort by x at mid (the order is constant on the interval)
		for a := 1; a < len(ord); a++ {
			v := ord[a]
			b := a - 1
			for b >= 0 && k.xm[ord[b]] > k.xm[v] {
				ord[b+1] = ord[b]
				b--
			}
			ord[b+1] = v
		}
		var gl, gr float64
		pl, pr := 0.0, 0.0
		wnd := 0
		for _, i := range ord {
			p := &lps[i]
			xl := clampUnit(p.x0 + (ya-p.y0)*p.sl)
			xr := clampUnit(p.x0 + (yb-p.y0)*p.sl)
			if k.filled(wnd) {
				if xl > pl {
					gl += xl - pl
				}
				if xr > pr {
					gr += xr - pr
				}
			}
			if xl > pl {
				pl = xl
			}
			if xr > pr {
				pr = xr
			}
			wnd += p.w
		}
		if k.filled(wnd) {
			gl += 1 - pl
			gr += 1 - pr
		}
		total += (gl + gr) / 2 * (yb - ya)
	}
	return clampUnit(total)
}

func clampUnit(x float64) float64 {
	if !(x > 0) {
		return 0
	}
	if x > 1 {
		return 1
	}
	return x
}

// rowCoverage fills cov[0..w) with the coverage of pixel row r from the edges that touch it.
func (k *vworker) rowCoverage(es []vedge, act []int32, r int, cov []float64) {
	w := k.w
	k.pieces = k.pieces[:0]
	k.events = k.events[:0]
	k.base = k.base[:0]
	k.dirty = false
	fr := float64(r)
	for _, ei := range act {
		e := &es[ei]
		if e.y1 <= fr || e.y0 >= fr+1 {
			continue
		}
		ya, yb := math.Max(e.y0, fr), math.Min(e.y1, fr+1)
		xa, xb := e.x0, e.x1
		if ya > e.y0 {
			xa = e.x0 + (ya-e.y0)*(e.x1-e.x0)/(e.y1-e.y0)
		}
		if yb < e.y1 {
			xb = e.x0 + (yb-e.y0)*(e.x1-e.x0)/(e.y1-e.y0)
		}
		k.splitPiece(xa, ya-fr, xb, yb-fr, int(e.d), w)
	}
	for i := range cov[:w] {
		cov[i] = 0
	}
	if len(k.pieces) == 0 && len(k.events) == 0 {
		return
	}
	pcs := k.pieces
	sort.Slice(pcs, func(i, j int) bool { return pcs[i].px < pcs[j].px })
	rule := k.rule
	_ = rule
	px := 0 // next pixel not yet written
	fillGap := func(to int) { // pixels [px, to) have no piece: constant coverage from the base alone
		if to <= px {
			return
		}
		if k.dirty {
			k.rebuildBase()
		}
		var c float64
		for _, s := range k.base {
			if k.filled(s.w) {
				c += s.y1 - s.y0
			}
		}
		c = clampUnit(c)
		if c > 0 {
			for x := px; x < to; x++ {
				cov[x] = c
			}
		}
		px = to
	}
	// base events recorded before the first pixel come from edges left of the canvas
	i := 0
	for i < len(pcs) {
		j := i
		p := int(pcs[i].px)
		for j < len(pcs) && int(pcs[j].px) == p {
			j++
		}
		fillGap(p)
		cov[p] = k.pixelCoverage(pcs[i:j])
		for _, q := range pcs[i:j] {
			k.addBase(q.y0, q.y1, int(q.w))
		}
		px = p + 1
		i = j
	}
	fillGap(w)
}

// splitPiece clips the row piece (x in canvas coordinates, y local to the row, ya < yb) to the canvas columns and
// cuts it at pixel boundaries. Whatever lies left of the canvas becomes base; whatever lies right of it is dropped.
func (k *vworker) splitPiece(xa, ya, xb, yb float64, d int, w int) {
	W := float64(w)
	if xa <= 0 && xb <= 0 {
		k.addBase(ya, yb, d)
		return
	}
	if xa >= W && xb >= W {
		return
	}
	// y of the piece as a function of x
	var yAt func(x float64) float64
	if xa == xb {
		yAt = func(float64) float64 { return ya }
	} else {
		sl := (yb - ya) / (xb - xa)
		yAt = func(x float64) float64 {
			if x == xa {
				return ya
			}
			if x == xb {
				return yb
			}
			return ya + (x-xa)*sl
		}
	}
	lo, hi := math.Min(xa, xb), math.Max(xa, xb)
	// part left of the canvas
	if lo < 0 {
		// the part of the piece left of the canvas: from the end that lies left of x = 0 to the height where it crosses
		y0 := yAt(0)
		a, b := ya, y0 // xa < 0: the piece starts left of the canvas
		if xa >= 0 {
			a, b = y0, yb // it ends there instead
		}
		if b > a {
			k.addBase(a, b, d)
		}
		lo = 0
	}
	if hi > W {
		hi = W
	}
	if xa == xb {
		// vertical piece: lives in the pixel to its right
		px := int(math.Floor(lo))
		if px >= w {
			return
		}
		k.pieces = append(k.pieces, vpiece{int32(px), lo - float64(px), ya, lo - float64(px), yb, int8(d)})
		return
	}
	first := int(math.Floor(lo))
	last := int(math.Ceil(hi)) - 1
	if last < first {
		last = first
	}
	for px := first; px <= last && px < w; px++ {
		cl, cr := math.Max(lo, float64(px)), math.Min(hi, float64(px+1))
		if cr < cl {
			continue
		}
		y0, y1 := yAt(cl), yAt(cr)
		if cl == cr {
			continue
		}
		x0, x1 := cl-float64(px), cr-float64(px)
		if y0 > y1 {
			x0, x1 = x1, x0
			y0, y1 = y1, y0
		}
		if !(y1 > y0) {
			continue
		}
		k.pieces = append(k.pieces, vpiece{int32(px), x0, y0, x1, y1, int8(d)})
	}
}

// vecRasterRows runs the coverage of every pixel row, in parallel bands of rows; fn receives the row index and its
// coverage buffer (reused: copy what you need). The result of each row does not depend on scheduling.
func vecRasterRows(subs []vsub, w, h, rule int, fn func(y int, cov []float64)) {
	es := vecEdges(subs, h)
	nch := (h + vecChunkRows - 1) / vecChunkRows
	buckets := make([][]int32, nch)
	for i := range es {
		c0 := int(math.Max(0, math.Floor(es[i].y0))) / vecChunkRows
		c1 := int(math.Min(float64(h-1), math.Floor(es[i].y1))) / vecChunkRows
		for c := c0; c <= c1 && c < nch; c++ {
			buckets[c] = append(buckets[c], int32(i))
		}
	}
	workers := runtime.NumCPU()
	if workers > 8 {
		workers = 8
	}
	if workers < 1 {
		workers = 1
	}
	if nch < workers {
		workers = nch
	}
	var wg sync.WaitGroup
	next := make(chan int, nch)
	for c := 0; c < nch; c++ {
		next <- c
	}
	close(next)
	var perr interface{}
	var mu sync.Mutex
	for t := 0; t < workers; t++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer func() {
				if r := recover(); r != nil {
					mu.Lock()
					perr = r
					mu.Unlock()
				}
			}()
			k := &vworker{w: w, rule: rule}
			cov := make([]float64, w)
			for c := range next {
				y0 := c * vecChunkRows
				y1 := y0 + vecChunkRows
				if y1 > h {
					y1 = h
				}
				for y := y0; y < y1; y++ {
					k.rowCoverage(es, buckets[c], y, cov)
					fn(y, cov)
				}
			}
		}()
	}
	wg.Wait()
	if perr != nil {
		panic(perr)
	}
}

// ---- paints -------------------------------------------------------------------------------------------------------

type vstop struct{ off, r, g, b, a float64 }

type vpaint struct {
	kind           int // 0 solid, 1 linear, 2 radial
	col            [4]float64
	inv            vmat // device -> paint space
	spread         int
	x1, y1, x2, y2 float64
	cx, cy, r      float64
	fx, fy         float64
	stops          []vstop
	degenerate     bool // gradient with no extent: paints its last stop
}

// vecPaint reads a paint array:
//
//	[0 r g b a]                                         solid (r g b 0..255, a 0..1)
//	[1 m0..m5 spread x1 y1 x2 y2 n (off r g b a)*n]      linear gradient, m maps gradient space to the device
//	[2 m0..m5 spread cx cy r fx fy n (off r g b a)*n]    radial gradient (focal point inside the circle)
//
// spread: 0 pad, 1 reflect, 2 repeat.
func vecPaint(v Val) *vpaint {
	a := v.arr()
	if len(a) == 0 {
		fail("vector: empty paint")
	}
	for i, x := range a {
		if math.IsNaN(x) || math.IsInf(x, 0) || math.Abs(x) > vecMaxCoord {
			fail("vector: paint value %d is not finite", i)
		}
	}
	p := &vpaint{kind: int(a[0])}
	col := func(r, g, b, al float64, what string) [4]float64 {
		if r < 0 || r > 255 || g < 0 || g > 255 || b < 0 || b > 255 || al < 0 || al > 1 {
			fail("vector: %s colour out of range (rgb 0..255, alpha 0..1)", what)
		}
		return [4]float64{r, g, b, al}
	}
	switch p.kind {
	case 0:
		if len(a) != 5 {
			fail("vector: a solid paint is [0 r g b a]")
		}
		p.col = col(a[1], a[2], a[3], a[4], "solid")
	case 1, 2:
		hdr := 12 // index of n
		if p.kind == 2 {
			hdr = 13
		}
		if len(a) < hdr+1+5 {
			fail("vector: gradient paint is too short")
		}
		var m vmat
		copy(m[:], a[1:7])
		inv, ok := m.inverse()
		if !ok {
			fail("vector: the gradient matrix is not invertible")
		}
		p.inv = inv
		if a[7] != 0 && a[7] != 1 && a[7] != 2 {
			fail("vector: gradient spread must be 0 (pad), 1 (reflect) or 2 (repeat)")
		}
		p.spread = int(a[7])
		i := 8
		if p.kind == 1 {
			p.x1, p.y1, p.x2, p.y2 = a[8], a[9], a[10], a[11]
			i = 12
			p.degenerate = p.x1 == p.x2 && p.y1 == p.y2
		} else {
			p.cx, p.cy, p.r, p.fx, p.fy = a[8], a[9], a[10], a[11], a[12]
			i = 13
			if p.r < 0 {
				fail("vector: radial gradient radius is negative")
			}
			p.degenerate = p.r == 0
			if !p.degenerate && math.Hypot(p.fx-p.cx, p.fy-p.cy) >= p.r {
				fail("vector: the focal point of a radial gradient must be inside its circle")
			}
		}
		n := int(a[i])
		if float64(n) != a[i] || n < 1 || n > 256 || len(a) != i+1+n*5 {
			fail("vector: gradient needs 1 to 256 stops of 5 numbers each")
		}
		prev := 0.0
		for s := 0; s < n; s++ {
			b := i + 1 + s*5
			o := a[b]
			if o < 0 || o > 1 || o < prev {
				fail("vector: gradient stop offsets must be non-decreasing in 0..1")
			}
			prev = o
			c := col(a[b+1], a[b+2], a[b+3], a[b+4], "stop")
			p.stops = append(p.stops, vstop{o, c[0], c[1], c[2], c[3]})
		}
	default:
		fail("vector: unknown paint kind %d (0 solid, 1 linear, 2 radial)", p.kind)
	}
	return p
}

func (p *vpaint) stopColor(t float64) [4]float64 {
	st := p.stops
	if t <= st[0].off {
		return [4]float64{st[0].r, st[0].g, st[0].b, st[0].a}
	}
	n := len(st)
	if t >= st[n-1].off {
		return [4]float64{st[n-1].r, st[n-1].g, st[n-1].b, st[n-1].a}
	}
	// last stop whose offset <= t: at a hard stop the later colour wins
	i := sort.Search(n, func(i int) bool { return st[i].off > t }) - 1
	a, b := st[i], st[i+1]
	u := (t - a.off) / (b.off - a.off)
	return [4]float64{a.r + (b.r-a.r)*u, a.g + (b.g-a.g)*u, a.b + (b.b-a.b)*u, a.a + (b.a-a.a)*u}
}

func (p *vpaint) spreadT(t float64) float64 {
	switch p.spread {
	case 1:
		u := math.Mod(t, 2)
		if u < 0 {
			u += 2
		}
		if u > 1 {
			u = 2 - u
		}
		return u
	case 2:
		return t - math.Floor(t)
	}
	return t
}

// at returns the colour and alpha of the paint at the centre of device pixel (x, y).
func (p *vpaint) at(x, y int) [4]float64 {
	if p.kind == 0 {
		return p.col
	}
	if p.degenerate {
		s := p.stops[len(p.stops)-1]
		return [4]float64{s.r, s.g, s.b, s.a}
	}
	q := p.inv.apply(vpt{float64(x) + 0.5, float64(y) + 0.5})
	var t float64
	if p.kind == 1 {
		dx, dy := p.x2-p.x1, p.y2-p.y1
		t = ((q.x-p.x1)*dx + (q.y-p.y1)*dy) / (dx*dx + dy*dy)
	} else {
		ex, ey := p.cx-p.fx, p.cy-p.fy
		dx, dy := q.x-p.fx, q.y-p.fy
		a := ex*ex + ey*ey - p.r*p.r // < 0: the focus is inside
		b := dx*ex + dy*ey
		cc := dx*dx + dy*dy
		sq := math.Sqrt(math.Max(0, b*b-a*cc))
		t = (b - sq) / a
	}
	return p.stopColor(p.spreadT(t))
}

// vecBlend is the blend of img_blend: x is the backdrop and y the source, both 0..1.
func vecBlend(mode int, x, y float64) float64 {
	switch mode {
	case 0:
		return y
	case 1:
		return math.Min(1, x+y)
	case 2:
		return x * y
	case 3:
		return 1 - (1-x)*(1-y)
	case 4:
		if x < 0.5 {
			return 2 * x * y
		}
		return 1 - 2*(1-x)*(1-y)
	case 5:
		return (1-2*y)*x*x + 2*y*x
	}
	return math.Abs(x - y)
}

func vecDim(v Val) int {
	n := v.int()
	if n <= 0 || n > studioMaxSide {
		fail("vector: image sides must be between 1 and %d", studioMaxSide)
	}
	return n
}

// vecFillBuiltin: vec_fill(img, w, h, path, rule, paint, opacity, mode) -> new image.
func vecFillBuiltin(a []Val) Val {
	w, h := vecDim(a[1]), vecDim(a[2])
	src := studioImage(a[0], w, h)
	p := a[3].arr()
	vecCheck(p)
	rule := a[4].int()
	if rule != 0 && rule != 1 {
		fail("vector: fill rule must be 0 (non-zero) or 1 (even-odd)")
	}
	paint := vecPaint(a[5])
	op := vecArgNum(a[6], "opacity", 0, 1)
	mode := a[7].int()
	if mode < 0 || mode > 6 {
		fail("vector: blend mode must be 0..6 (as img_blend)")
	}
	out := make([]float64, len(src))
	copy(out, src)
	subs := vecFlatten(p, vecFillTol)
	vecRasterRows(subs, w, h, rule, func(y int, cov []float64) {
		row := out[y*w*3 : (y+1)*w*3]
		for x := 0; x < w; x++ {
			c := cov[x]
			if c <= 0 {
				continue
			}
			col := paint.at(x, y)
			al := c * op * col[3]
			if al <= 0 {
				continue
			}
			for ch := 0; ch < 3; ch++ {
				d := math.Min(255, math.Max(0, row[x*3+ch]))
				var t float64 // the source after blending, 0..255
				if mode == 0 {
					t = col[ch] // exact: a covered pixel becomes the paint, bit for bit
				} else {
					t = vecBlend(mode, d/255, clamp01(col[ch]/255)) * 255
				}
				if al >= 1 {
					row[x*3+ch] = t
				} else {
					row[x*3+ch] = d + (t-d)*al
				}
			}
		}
	})
	return Val{A: out, K: 1}
}

// vecMaskBuiltin: vec_mask(w, h, path, rule) -> w*h*3 coverage (0..255 in every channel), usable with img_mix.
func vecMaskBuiltin(a []Val) Val {
	w, h := vecDim(a[0]), vecDim(a[1])
	p := a[2].arr()
	vecCheck(p)
	rule := a[3].int()
	if rule != 0 && rule != 1 {
		fail("vector: fill rule must be 0 (non-zero) or 1 (even-odd)")
	}
	out := make([]float64, w*h*3)
	vecRasterRows(vecFlatten(p, vecFillTol), w, h, rule, func(y int, cov []float64) {
		for x := 0; x < w; x++ {
			v := cov[x] * 255
			o := (y*w + x) * 3
			out[o], out[o+1], out[o+2] = v, v, v
		}
	})
	return Val{A: out, K: 1}
}
