package main

// Bounded orthographic triangle rasterizer for hosted STUDIO, including WASI.
// NXM1 stores little-endian signed XYZ/32000 and zero-based uint32 indices.
import (
	"encoding/binary"
	"math"
)

type scVec struct{ x, y, z float64 }

func (a scVec) sub(b scVec) scVec   { return scVec{a.x - b.x, a.y - b.y, a.z - b.z} }
func (a scVec) add(b scVec) scVec   { return scVec{a.x + b.x, a.y + b.y, a.z + b.z} }
func (a scVec) mul(s float64) scVec { return scVec{a.x * s, a.y * s, a.z * s} }
func (a scVec) dot(b scVec) float64 { return a.x*b.x + a.y*b.y + a.z*b.z }
func (a scVec) cross(b scVec) scVec {
	return scVec{a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x}
}
func (a scVec) unit() scVec {
	if d := a.dot(a); d > 1e-20 {
		return a.mul(1 / math.Sqrt(d))
	}
	return scVec{}
}

type scBasis struct{ u, v, w scVec }

func (b scBasis) project(p scVec) scVec { return scVec{p.dot(b.u), p.dot(b.v), p.dot(b.w)} }
func scAxes(yaw, pitch float64) scBasis {
	s, c := math.Sincos(yaw * math.Pi / 180)
	t, d := math.Sincos(pitch * math.Pi / 180)
	u := scVec{c, 0, -s}
	w := scVec{s * d, t, c * d}
	return scBasis{u, w.cross(u), w}
}

type scMesh struct {
	pos, norm []scVec
	tri       [][3]int
}

func scDecode(data string, camera scBasis) scMesh {
	if len(data) < 12 || len(data) > 18<<20 || data[:4] != "NXM1" {
		fail("sculpt: invalid NXM1")
	}
	b := []byte(data)
	nv := int(binary.LittleEndian.Uint32(b[4:]))
	nt := int(binary.LittleEndian.Uint32(b[8:]))
	if nv < 3 || nv > 600000 || nt < 1 || nt > 1100000 || len(data) != 12+nv*6+nt*12 {
		fail("sculpt: invalid mesh size")
	}
	m := scMesh{make([]scVec, nv), make([]scVec, nv), make([][3]int, nt)}
	coord := func(i int) float64 { return float64(int16(binary.LittleEndian.Uint16(b[i:]))) / 32000 }
	for i := range m.pos {
		k := 12 + i*6
		m.pos[i] = camera.project(scVec{coord(k), coord(k + 2), coord(k + 4)})
	}
	for i := range m.tri {
		for j := 0; j < 3; j++ {
			v := int(binary.LittleEndian.Uint32(b[12+nv*6+i*12+4*j:]))
			if v < 0 || v >= nv {
				fail("sculpt: bad index")
			}
			m.tri[i][j] = v
		}
		f := m.tri[i]
		p := m.pos[f[0]]
		n := m.pos[f[1]].sub(p).cross(m.pos[f[2]].sub(p))
		for _, v := range f {
			m.norm[v] = m.norm[v].add(n)
		}
	}
	for i, n := range m.norm {
		m.norm[i] = n.unit()
	}
	return m
}

type scView struct {
	w, h          int
	scale, cx, cy float64
	basis         scBasis
}

func (v scView) screen(p scVec) scVec {
	q := v.basis.project(p)
	return scVec{v.cx + v.scale*q.x, v.cy - v.scale*q.y, q.z}
}

// Pixel centers are (i+.5,j+.5). Larger camera-space z wins.
// Limit total traversal even for pathological, highly overlapping input.
func (v scView) draw(m scMesh, normals []scVec) []float64 {
	return v.raster(m, normals, nil)
}

func (v scView) raster(m scMesh, normals []scVec, hits []int) []float64 {
	z := make([]float64, v.w*v.h)
	for i := range z {
		z[i] = -4
	}
	xy := make([]scVec, len(m.pos))
	for i, p := range m.pos {
		xy[i] = v.screen(p)
	}
	left := int64(120000000)
	for face, f := range m.tri {
		p, q, r := xy[f[0]], xy[f[1]], xy[f[2]]
		a, b := q.sub(p), r.sub(p)
		det := a.x*b.y - b.x*a.y
		if math.Abs(det) < 1e-10 {
			continue
		}
		x0, x1 := max(0, int(math.Floor(min(p.x, q.x, r.x)))), min(v.w, int(math.Ceil(max(p.x, q.x, r.x))))
		y0, y1 := max(0, int(math.Floor(min(p.y, q.y, r.y)))), min(v.h, int(math.Ceil(max(p.y, q.y, r.y))))
		if x1 <= x0 || y1 <= y0 {
			continue
		}
		left -= int64(x1-x0) * int64(y1-y0)
		if left < 0 {
			fail("sculpt: raster budget exceeded")
		}
		for j := y0; j < y1; j++ {
			dy := float64(j) + 0.5 - p.y
			for i := x0; i < x1; i++ {
				dx := float64(i) + 0.5 - p.x
				u, t := (dx*b.y-dy*b.x)/det, (dy*a.x-dx*a.y)/det
				if u < -1e-9 || t < -1e-9 || u+t > 1+1e-9 {
					continue
				}
				k := j*v.w + i
				depth := p.z + u*a.z + t*b.z
				if depth <= z[k] {
					continue
				}
				z[k] = depth
				if hits != nil {
					hits[k] = face
				}
				if normals != nil {
					n := m.norm[f[0]].mul(1 - u - t).add(m.norm[f[1]].mul(u)).add(m.norm[f[2]].mul(t)).unit()
					if n.z < 0 {
						n = n.mul(-1)
					}
					normals[k] = n
				}
			}
		}
	}
	return z
}

// Match blocker depth to the receiver plane at each texel center. A
// continuous tent filter keeps camera movement from snapping the shadow.
func (v scView) shadow(p, n scVec, z []float64) float64 {
	q, l := v.screen(p), v.basis.project(n)
	value, weight := 0., 0.
	inv := 1 / (v.scale * max(0.15, l.z))
	for y := int(q.y) - 2; y <= int(q.y)+2; y++ {
		dy := float64(y) + 0.5 - q.y
		for x := int(q.x) - 2; x <= int(q.x)+2; x++ {
			if x < 0 || x >= v.w || y < 0 || y >= v.h {
				continue
			}
			dx := float64(x) + 0.5 - q.x
			w := (2.5 - math.Abs(dx)) * (2.5 - math.Abs(dy))
			adjust := min(0.04, max(-0.002, (l.y*dy-l.x*dx)*inv))
			value += w * clamp01((z[y*v.w+x]-q.z-adjust-0.005)*45)
			weight += w
		}
	}
	if weight == 0 {
		return 0
	}
	return value / weight
}

// Screen-space ambient occlusion from nearby geometry above the tangent.
func (v scView) occlusion(x, y int, n scVec, depth []float64) float64 {
	k := y*v.w + x
	sum := 0.
	for _, step := range []float64{0.009, 0.025, 0.067} {
		d := max(1, int(v.scale*step))
		for _, dir := range [8][2]int{{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, -1}, {1, -1}, {-1, 1}} {
			dx, dy := dir[0]*d, dir[1]*d
			if x+dx < 0 || x+dx >= v.w || y+dy < 0 || y+dy >= v.h {
				continue
			}
			dz := depth[k+dy*v.w+dx] - depth[k]
			if math.Abs(dz) > 0.18 {
				continue
			}
			delta := scVec{float64(dx) / v.scale, -float64(dy) / v.scale, dz}
			sum += max(0., n.dot(delta.unit())-0.05)
		}
	}
	return min(0.85, sum/12)
}

func scTone(x float64) float64 {
	x = max(x, 0)
	return 255 * math.Sqrt(clamp01(x*(2.51*x+0.03)/(x*(2.43*x+0.59)+0.14)))
}

func sculptImage(data string, w, h int, a []float64) Val {
	if w < 16 || h < 16 || w > 2048 || h > 2048 || w*h > 2400000 || len(a) != 8 {
		fail("sculpt: invalid output or controls")
	}
	for _, x := range a {
		if math.IsNaN(x) || math.IsInf(x, 0) || math.Abs(x) > 360 {
			fail("sculpt: invalid control")
		}
	}
	if a[2] < 0.1 || a[2] > 6 || math.Abs(a[3]) > 2 || math.Abs(a[4]) > 2 || a[7] < 0 || a[7] > 2 || math.Trunc(a[7]) != a[7] {
		fail("sculpt: invalid framing or pass")
	}
	m := scDecode(data, scAxes(a[0], a[1]))
	scale := float64(h) * a[2]
	cam := scView{w, h, scale, float64(w)/2 - a[3]*scale, float64(h)/2 + a[4]*scale, scAxes(0, 0)}
	normals := make([]scVec, w*h)
	z := cam.draw(m, normals)
	lamp := scView{1024, 1024, 284, 512, 512, scAxes(a[5], a[6])}
	var shadow []float64
	if a[7] == 1 {
		shadow = lamp.draw(m, nil)
	}
	key := lamp.basis.w
	rim := scVec{-key.x, 0.32, -0.48}.unit()
	rgb := make([]float64, w*h*3)
	for k, d := range z {
		i, j := k%w, k/w
		u, v := float64(i)/float64(w)-0.5, float64(j)/float64(h)-0.5
		c := scVec{10, 10, 10}
		if a[7] == 2 {
			c = scVec{}
			if d > -4 {
				c = scVec{1, 1, 1}.mul(128 + 64*d)
			}
		} else if d > -4 {
			n := normals[k]
			l := max(0., n.dot(key))
			if a[7] == 0 {
				c = scVec{1, 1, 1}.mul(36 + 195*l)
			} else {
				p := scVec{(float64(i) + 0.5 - cam.cx) / scale, (cam.cy - float64(j) - 0.5) / scale, d}
				shade := lamp.shadow(p, n, shadow)
				ao := 1 - cam.occlusion(i, j, normals[k], z)
				wrap := max(0., (n.dot(key)+0.13)/1.13)
				direct := wrap * (1 - 0.93*shade) * ao
				fill := (0.022 + 0.018*n.y) * ao * ao
				edge := max(0., rim.dot(n))
				blue := edge * edge * ao * 0.65
				shine := max(0., n.dot(key.add(scVec{0, 0, 1}).unit()))
				for t := 0; t < 5; t++ {
					shine *= shine
				}
				spec := 0.11 * shine * (1 - shade)
				c = scVec{scTone(1.18*direct + fill + 0.27*blue + spec), scTone(0.84*direct + 1.23*fill + 0.63*blue + spec), scTone(0.54*direct + 1.85*fill + blue + spec)}
			}
		} else if a[7] == 1 {
			halo := math.Exp(-6 * ((u+0.18)*(u+0.18) + (v+0.14)*(v+0.14)))
			c = (scVec{7, 10, 16}).add(scVec{15, 29, 38}.mul(halo))
		}
		rgb[3*k], rgb[3*k+1], rgb[3*k+2] = c.x, c.y, c.z
	}
	return Val{K: 1, A: rgb}
}
