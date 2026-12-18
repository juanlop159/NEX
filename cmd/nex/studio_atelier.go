package main

import "math"

// Parametric solids in camera-independent scene units. The NEX scene
// supplies dimensions, pose and material for every instance.
type atPart struct {
	kind                  int
	center, radius, color scVec
	metal                 float64
	axes                  scBasis
}

func (b scBasis) unproject(p scVec) scVec {
	return b.u.mul(p.x).add(b.v.mul(p.y)).add(b.w.mul(p.z))
}
func atPartFrom(a []float64) atPart {
	if len(a) != 11 {
		fail("atelier: expected 11 fields")
	}
	for _, x := range a {
		if math.IsNaN(x) || math.IsInf(x, 0) || math.Abs(x) > 16777215 {
			fail("atelier: invalid field")
		}
	}
	if a[0] != math.Trunc(a[0]) || a[0] < 0 || a[0] > 6 || a[9] < 0 || math.Trunc(a[9]) != a[9] || a[10] < 0 || a[10] > 1 || math.Abs(a[7]) > 360 || math.Abs(a[8]) > 360 {
		fail("atelier: shape, pose or material")
	}
	for i := 1; i <= 3; i++ {
		if math.Abs(a[i]) > 3 || a[i+3] < 0.0001 || a[i+3] > 3 {
			fail("atelier: invalid dimensions")
		}
	}
	c := int(a[9])
	s, t := math.Sincos(a[7] * math.Pi / 180)
	yaw := scAxes(a[8], 0)
	u, v := scVec{t, s, 0}, scVec{-s, t, 0}
	roll := scBasis{u, v, scVec{0, 0, 1}}
	return atPart{int(a[0]), scVec{a[1], a[2], a[3]}, scVec{a[4], a[5], a[6]}, scVec{float64(c >> 16), float64((c >> 8) & 255), float64(c & 255)}, a[10], scBasis{roll.unproject(yaw.u), v, roll.unproject(yaw.w)}}
}
func atGauss(x, y float64) float64 { return math.Exp(-x*x - y*y) }
func atFace(x, y float64) float64 {
	d := math.Abs(x)
	nose := .22*atGauss(x/.14, (y+.12)/.34) + .16*atGauss(x/.15, (y+.29)/.085)
	brow := .07 * atGauss((d-.36)/.32, (y-.17)/.1)
	eye := .12 * atGauss((d-.37)/.25, (y-.035)/.105)
	cheek := .085 * atGauss((d-.45)/.26, (y+.2)/.22)
	chin := .095 * atGauss(x/.32, (y+.76)/.19)
	mouth := .075 * atGauss(x/.3, (y+.51)/.09)
	return nose + brow - eye + cheek + chin + mouth
}

// Shared seams and area-weighted normals. Rings have a periodic second axis.
func (p atPart) appendMesh(m *scMesh, cam scBasis) {
	start := len(m.pos)
	vertex := func(x, y, z float64) {
		q := scVec{x * p.radius.x, y * p.radius.y, z * p.radius.z}
		m.pos = append(m.pos, cam.project(p.center.add(p.axes.unproject(q))))
	}
	quad := func(a, b, c, d int) { m.tri = append(m.tri, [3]int{a, b, c}, [3]int{a, c, d}) }
	if p.kind == 1 {
		for _, b := range []scBasis{scAxes(0, 0), scAxes(180, 0), scAxes(90, 0), scAxes(-90, 0), scAxes(0, 90), scAxes(0, -90)} {
			k := len(m.pos)
			for _, a := range []scVec{{-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}} {
				q := b.unproject(a)
				vertex(q.x, q.y, q.z)
			}
			quad(k, k+1, k+2, k+3)
		}
	} else {
		n, r := 24, 14
		if max(p.radius.x, p.radius.y) < .1 {
			n, r = 12, 8
		}
		switch p.kind {
		case 2:
			n, r = 96, 10
		case 3:
			n, r = 48, 48
		case 4:
			n, r = 60, 44
			if p.radius.y > .18 {
				n, r = 192, 136
			}
		case 5:
			n, r = 88, 26
		case 6:
			n, r = 40, 4
		}
		for i := 0; i <= r; i++ {
			t := float64(i) / float64(r)
			y, rad := math.Sincos(math.Pi * (t - .5))
			for j := 0; j < n; j++ {
				a := 2 * math.Pi * float64(j) / float64(n)
				s, c := math.Sincos(a)
				x, h, z := c*rad, y, s*rad
				switch p.kind {
				case 2:
					if i == r {
						continue
					}
					u, v := math.Sincos(2 * math.Pi * t)
					x, h, z = c*(.92+.08*v), s*(.92+.08*v), u
				case 3:
					h = t*2 - 1
					w := .32 + .66*atGauss((t-.37)/.28, 0) + .18*atGauss((t-.97)/.035, 0) + .14*atGauss((t-.03)/.04, 0)
					if i == 0 || i == r {
						w = 0
					}
					x, z = c*w, s*w
				case 4:
					x *= 1 + .19*min(0., y)
					if z > 0 {
						z += atFace(x, h) * min(1., 4*z)
					}
				case 5:
					w := (1 - .19*y) * (.94 + .045*math.Cos(14*a+2*y) + .025*math.Cos(9*a-4*y))
					x *= w
					z *= w
				case 6:
					h = max(-1., min(1., 2*t*2-2))
					if i == 0 || i == r {
						x, z = 0, 0
					} else {
						x, z = c, s
					}
				}
				vertex(x, h, z)
			}
		}
		for i := 0; i < r; i++ {
			k := start + i*n
			l := k + n
			if p.kind == 2 && i == r-1 {
				l = start
			}
			for j := 0; j < n; j++ {
				h := (j + 1) % n
				quad(k+j, l+j, l+h, k+h)
			}
		}
	}
}
func atGeometry(parts []atPart, cam scBasis) (scMesh, []int) {
	var m scMesh
	var ids []int
	for i, p := range parts {
		p.appendMesh(&m, cam)
		if len(m.tri) > 650000 {
			fail("atelier: triangle budget")
		}
		for len(ids) < len(m.tri) {
			ids = append(ids, i)
		}
	}
	m.norm = make([]scVec, len(m.pos))
	for _, f := range m.tri {
		p := m.pos[f[0]]
		n := m.pos[f[1]].sub(p).cross(m.pos[f[2]].sub(p))
		for _, v := range f {
			m.norm[v] = m.norm[v].add(n)
		}
	}
	for i, v := range m.norm {
		m.norm[i] = v.unit()
	}
	return m, ids
}
func atMix(a, b scVec, t float64) scVec { t = clamp01(t); return a.mul(1 - t).add(b.mul(t)) }
func (p atPart) pigment(pt scVec) scVec {
	base := p.color
	if p.kind != 4 {
		return base
	}
	q := p.axes.project(pt.sub(p.center))
	if q.z <= 0 {
		return base
	}
	x, y := q.x/p.radius.x, q.y/p.radius.y
	d := math.Abs(x)
	base = atMix(base, scVec{173, 61, 37}, .29*atGauss((d-.48)/.25, (y+.21)/.17))
	ink := scVec{46, 23, 21}
	u := (d - .37) / .225
	if math.Abs(u) < 1 {
		curve := 1 - u*u
		v := y - .03 - .016*u
		if math.Abs(v) < .058*curve {
			base = scVec{241, 206, 161}
			pupil := math.Hypot((x-math.Copysign(.37, x)+.022)*.75, v-.012)
			if pupil < .061 {
				base = scVec{78, 58, 34}
			}
			if pupil < .037 {
				base = ink
			}
			if math.Hypot((x-math.Copysign(.37, x)+.044)*.75, v-.032) < .012 {
				base = scVec{255, 246, 201}
			}
		}
		base = atMix(base, ink, .97*atGauss((v-.057*curve)/.017, 0))
		base = atMix(base, ink, .48*atGauss((v+.057*curve)/.009, 0))
	}
	base = atMix(base, ink, .72*atGauss((y-.172+.59*(d-.37)*(d-.37))/.023, (d-.37)/.24))
	base = atMix(base, ink, .68*atGauss((d-.092)/.044, (y+.327)/.015))
	v := y + .533 - .46*x*x
	if d < .294 {
		span := 1 - (d/.294)*(d/.294)
		base = atMix(base, scVec{149, 51, 37}, .82*atGauss((v-.014*math.Sin(21*d))/(.002+.042*span), 0))
		base = atMix(base, ink, .83*atGauss(v/.009, 0))
	}
	return base
}

// Ridge samples are shared per column. Sky and water use a different
// parallax distance from the foreground solids.
func atHorizon(x float64, seed int64) [5]float64 {
	var ridges [5]float64
	for k := range ridges {
		ridges[k] = .31 - .135*float64(k) + .36*(noiseAt(x, float64(k), seed, .42, 6)-.5) + .08*math.Sin(6*x+float64(k))
	}
	return ridges
}
func atSky(x, y float64, r [5]float64, night bool) scVec {
	c := atMix(scVec{255, 194, 115}, scVec{44, 107, 112}, (y-.12)*1.1)
	if night {
		c = atMix(scVec{95, 151, 159}, scVec{9, 18, 43}, (y-.08)*1.05)
	}
	for k, h := range r {
		if h > y {
			a := float64(k) / 4
			c = atMix(scVec{137, 153, 128}, scVec{18, 50, 54}, a).mul(1 - .46*clamp01((h-y)*4))
			if night {
				c = atMix(scVec{52, 91, 114}, scVec{10, 21, 41}, a)
			}
		}
	}
	if y < -.25 {
		t := math.Sin(1270*y+math.Cos(7*x+31*y)) * .04
		c = atMix(scVec{28, 76, 76}, scVec{8, 22, 35}, -.25-y).mul(.96 + t)
		if night {
			c = c.mul(.52)
		}
	}
	return c
}
func atelierImage(scene []Val, w, h int, a []float64) Val {
	if w < 16 || h < 16 || w > 2048 || h > 2048 || w*h > 2400000 || len(a) != 6 || len(scene) == 0 || len(scene) > 1800 {
		fail("atelier: output, controls or scene size")
	}
	for _, x := range a {
		if math.IsNaN(x) || math.IsInf(x, 0) || math.Abs(x) > 360 {
			fail("atelier: invalid control")
		}
	}
	if math.Abs(a[0]) > 30 || a[1] < .5 || a[1] > 2 || (a[3] != 0 && a[3] != 1) || a[4] != math.Trunc(a[4]) || a[4] < 0 || a[4] > 2 || a[5] != math.Trunc(a[5]) {
		fail("atelier: framing, night, pass or seed")
	}
	parts := make([]atPart, len(scene))
	for i, v := range scene {
		parts[i] = atPartFrom(v.arr())
	}
	axes := scAxes(a[0], 0)
	m, ids := atGeometry(parts, axes)
	for i, p := range m.pos {
		m.pos[i] = p.mul(.34)
	}
	scale := float64(h) * .5 * a[1] / .34
	cam := scView{w, h, scale, float64(w) * .5, float64(h) * .5, scAxes(0, 0)}
	normals := make([]scVec, w*h)
	hits := make([]int, w*h)
	z := cam.raster(m, normals, hits)
	lamp := scView{1024, 1024, 595, 512, 512, scAxes(a[2], 32)}
	var shadow []float64
	if a[4] == 0 {
		shadow = lamp.draw(m, nil)
	}
	key := lamp.basis.w
	rim := scVec{-key.x, .26, -.4}.unit()
	out := make([]float64, w*h*3)
	hills := make([][5]float64, w)
	for i := range hills {
		hills[i] = atHorizon((float64(i)-cam.cx)/(scale*.34)-a[0]*.014, int64(a[5]))
	}
	for k, d := range z {
		x, y := k%w, k/w
		p := scVec{(float64(x) + .5 - cam.cx) / scale, (cam.cy - float64(y) - .5) / scale, d}
		var c scVec
		if d == -4 {
			if a[4] == 0 {
				c = atSky(p.x/.34, p.y/.34, hills[x], a[3] == 1)
			}
		} else if a[4] == 1 {
			c = scVec{1, 1, 1}.mul(128 + 68*d)
		} else if a[4] == 2 {
			id := 1 + ids[hits[k]]
			c = scVec{float64(id >> 8), float64(id & 255), 255}
		} else {
			part := parts[ids[hits[k]]]
			pt := axes.unproject(p.mul(1 / .34))
			base := part.pigment(pt)
			n := normals[k]
			ao := 1 - .82*cam.occlusion(x, y, n, z)
			shade := lamp.shadow(p, n, shadow)
			diff := clamp01((n.dot(key)+.28)/1.28) * (1 - .78*shade)
			spec := clamp01(n.dot(key.add(scVec{0, 0, 1}).unit()))
			spec *= spec
			spec *= spec
			spec *= spec
			spec *= spec
			metal := part.metal
			gloss := spec * (1 - shade) * (10 + metal*117)
			edge := clamp01(n.dot(rim))
			fill := (.32 + .11*n.y) * ao
			direct := diff * (.92 + .2*metal) * ao
			blue := edge * edge * ao * (.45 + metal*.55)
			g := .975 + .05*lattice(int64(1100*pt.x+300*pt.z), int64(1100*pt.y), int64(a[5]), 0)
			c = scVec{base.x*(direct*1.1+fill+.42*blue) + gloss, base.y*(direct+fill*1.05+.8*blue) + gloss*.89, base.z*(direct*.88+fill*1.31+blue) + gloss*.70}.mul(g)
			c = c.add(scVec{11, 23, 29}.mul(blue))
		}
		if a[4] == 0 {
			v := (float64(x)/float64(w) - .5)
			u := (float64(y)/float64(h) - .5)
			c = c.mul(1 - .68*(v*v+u*u))
		}
		out[3*k], out[3*k+1], out[3*k+2] = c.x, c.y, c.z
	}
	return arrVal(out)
}
