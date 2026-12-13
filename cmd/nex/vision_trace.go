//go:build nexvision

package main

import (
	"math"
	"runtime"
	"sync"
)

// The program supplies all geometry, material parameters, animation,
// lights, camera, environment and postprocessing. No I/O in this kernel.
func init() {
	for name, n := range map[string]int{"vision_trace": 8, "vision_hit": 3} {
		if _, ok := arities[name]; ok {
			panic("duplicate scene kernel " + name)
		}
		arities[name] = n
	}
	extraKernels["vision_trace"] = visionTrace
	extraKernels["vision_hit"] = visionHit
}
func visionHit(a []Val) Val {
	o := vrXYZ(vrNumbers(a[0], 3), 0)
	d := vrXYZ(vrNumbers(a[1], 3), 0).unit()
	vrNeed(d.dot(d) > .99)
	shapes := vrShapes(a[2])
	h := vrHit(shapes, o, d, vrFar)
	if h.obj == nil {
		return Val{K: 1, A: make([]float64, 5)}
	}
	return Val{K: 1, A: []float64{float64(h.obj.id), h.t, h.n.x, h.n.y, h.n.z}}
}
func vrShapes(v Val) []vrShape {
	entries := *v.list()
	vrNeed(len(entries) <= 128)
	shapes := make([]vrShape, len(entries))
	mapped := 0
	for i, e := range entries {
		if e.K != 3 {
			shapes[i] = vrParseShape(e)
			continue
		}
		tex := *e.list()
		vrNeed(len(tex) == 5)
		shape := vrParseShape(tex[0])
		vrNeed(shape.kind == 0)
		w, h := vrNat(tex[1].num(), 1, 2048), vrNat(tex[2].num(), 1, 2048)
		mapped += w * h
		vrNeed(mapped <= 4194304)
		data := vrNumbers(tex[3], 3*w*h)
		for _, c := range data {
			vrBound(c, 0, 255)
		}
		shape.mapRGB = &vrTexture{data, w, h, vrBound(tex[4].num(), -1e5, 1e5)}
		shapes[i] = shape
	}
	return shapes
}

type vrLight struct {
	position, energy vrVec
	radius, halo     float64
}

type vrView struct {
	eye, forward, right, up                     vrVec
	tan, angle, u, v, exposure, focus, aperture float64
	samples, bounces                            int
	time, fog, ambient                          float64
	aux                                         bool
}
type vrScene struct {
	view    vrView
	objects []vrShape
	lights  []vrLight
	texture []vrVec
	tw, th  int
	cone    float64
}

func vrCamera(v Val) vrView {
	a := vrNumbers(v, 20)
	eye := vrXYZ(a, 0)
	f := vrXYZ(a, 3).sub(eye).unit()
	r := f.cross(vrVec{0, 1, 0}).unit()
	vrNeed(r.dot(r) > .99)
	up := r.cross(f)
	sa, ca := math.Sincos(a[7] * math.Pi / 180)
	return vrView{eye, f, r.scale(ca).plus(up.scale(sa)), up.scale(ca).sub(r.scale(sa)),
		math.Tan(vrBound(a[6], 1, 140) * math.Pi / 360), vrBound(a[8], 1, 180) * math.Pi / 180,
		vrBound(a[9], 0, 1), vrBound(a[10], 0, 1), vrBound(a[11], .001, 100),
		vrBound(a[12], .001, 1e5), vrBound(a[13], 0, 10), vrNat(a[14], 1, 64), vrNat(a[15], 0, 8),
		vrBound(a[16], -1e6, 1e6), vrBound(a[17], 0, 1), vrBound(a[18], 0, 20), vrNat(a[19], 0, 1) == 1}
}
func vrParseLight(v Val) vrLight {
	a := vrNumbers(v, 7)
	vrNat(a[3], 0, 16777215)
	return vrLight{vrXYZ(a, 0), vrRGB(a[3]).scale(vrBound(a[4], 0, 1e5)), vrBound(a[5], .001, 100), vrBound(a[6], 0, 100)}
}

func (s *vrScene) environment(d vrVec) vrVec {
	// Sky plate mapped to an angular field. Mirror the rear hemisphere
	// so reflections never sample outside the supplied image.
	u := clamp01(s.view.u + math.Atan2(d.x, math.Abs(d.z))/s.view.angle)
	v := clamp01(s.view.v - math.Asin(max(-1, min(1, d.y)))*float64(s.tw)/(s.view.angle*float64(s.th)))
	x, y := u*float64(s.tw-1), v*float64(s.th-1)
	i, j := int(x), int(y)
	a, b := x-float64(i), y-float64(j)
	k, l := min(i+1, s.tw-1), min(j+1, s.th-1)
	top := s.texture[j*s.tw+i].mix(s.texture[j*s.tw+k], a)
	bottom := s.texture[l*s.tw+i].mix(s.texture[l*s.tw+k], a)
	return top.mix(bottom, b)
}

// Superposed wave slopes in world units. Direction is fixed within each
// mode and phase speed varies with wavelength. Geometry stays planar.
func vrWaves(normal, p vrVec, t, strength, footprint float64) vrVec {
	x, z := p.x, p.z
	dx, dz := 0., 0.
	for i := 0; i < 6; i++ {
		k := float64(uint(1) << uint(i))
		wx := 2.7 * k
		if i%2 == 1 {
			wx = -1.9 * k
		}
		wz := 5.8 * k
		// Filter slopes by the projected pixel footprint. Distant waves
		// cover many periods at grazing incidence and must average out.
		freq := math.Sqrt(wx*wx + wz*wz)
		spread := .45 * footprint * freq
		if spread > 5 {
			continue
		}
		visibility := math.Exp(-.5 * spread * spread)
		slope := math.Cos(x*wx+z*wz+t*math.Sqrt(9.81*freq)+float64(i*i)) * strength * visibility / (k*.55 + 1)
		dx += slope * wx / k
		dz += slope * wz / k
	}
	return normal.plus(vrVec{dx, 0, dz}).unit()
}

var vrWhite = vrVec{1, 1, 1}

func vrFresnel(t float64) float64 {
	a := 1 - clamp01(t)
	return a * a * a * a * a
}

// Glass transmits direct light in this approximation. Continue looking
// for opaque blockers beyond each such interface, up to the lamp.
func (s *vrScene) blocked(o, d vrVec, limit float64) bool {
	hit := vrContact{t: limit}
	for i := range s.objects {
		if s.objects[i].ior == 0 {
			s.objects[i].intersect(o, d, &hit)
			if hit.obj != nil {
				return true
			}
		}
	}
	return false
}
func (s *vrScene) direct(p, n, v vrVec, m *vrShape, f0 vrVec) vrVec {
	result := m.base.scale(m.emission)
	diffuse := m.base.scale((1 - m.metal) / math.Pi)
	if m.ior > 0 {
		diffuse = vrVec{}
	}
	if diffuse.max() > 0 {
		ambient := s.environment(n)
		result = result.plus(ambient.mul(diffuse).scale(s.view.ambient))
	}
	nv := max(.001, n.dot(v))
	for i := range s.lights {
		lamp := &s.lights[i]
		a := lamp.position.sub(p)
		r2 := a.dot(a)
		if r2 < 1e-12 {
			continue
		}
		radius := math.Sqrt(r2)
		l := a.scale(1 / radius)
		nl := n.dot(l)
		if nl <= 0 {
			continue
		}
		if s.blocked(p.plus(n.scale(4*vrEps)), l, radius-vrEps) {
			continue
		}
		h := v.plus(l).unit()
		nh := clamp01(n.dot(h))
		// GGX with a finite-radius light approximation.
		alpha := min(1, m.rough*m.rough+lamp.radius/(2*radius))
		aa := alpha * alpha
		x := nh*nh*(aa-1) + 1
		distribution := aa / (math.Pi * x * x)
		gv := nl * math.Sqrt(nv*nv*(1-aa)+aa)
		gl := nv * math.Sqrt(nl*nl*(1-aa)+aa)
		visible := .5 / max(1e-7, gv+gl)
		f := f0.mix(vrWhite, vrFresnel(v.dot(h)))
		reflectance := diffuse.mul(vrWhite.sub(f)).plus(f.scale(distribution * visible))
		result = result.plus(lamp.energy.mul(reflectance).scale(nl / (r2 + lamp.radius*lamp.radius)))
	}
	return result
}
func (s *vrScene) glow(o, d vrVec, t float64) vrVec {
	sum := vrVec{}
	for i := range s.lights {
		light := &s.lights[i]
		if light.halo == 0 {
			continue
		}
		v := light.position.sub(o)
		at := v.dot(d)
		if at <= 0 {
			continue
		}
		dist2 := max(0, v.dot(v)-at*at)
		if at > t {
			delta := at - t
			dist2 += delta * delta
		}
		k := dist2 / (light.halo * light.halo)
		if k > 12 {
			continue
		}
		sum = sum.plus(light.energy.scale(.09 * math.Exp(-k) / (1 + 5*k)))
	}
	return sum
}
func (s *vrScene) radiance(o, d vrVec) (vrVec, float64, float64) {
	throughput := vrWhite
	result := vrVec{}
	depth, id := 0., 0.
	for bounce := 0; bounce <= s.view.bounces; bounce++ {
		h := vrHit(s.objects, o, d, vrFar)
		result = result.plus(throughput.mul(s.glow(o, d, h.t)))
		if h.obj == nil {
			result = result.plus(throughput.mul(s.environment(d)))
			break
		}
		m := h.obj
		if m.mapRGB != nil {
			local := *m
			local.base = local.base.mul(local.mapRGB.sample(h.n))
			m = &local
		}
		if bounce == 0 {
			depth = h.t
			id = float64(m.id)
		}
		p := o.plus(d.scale(h.t))
		n := h.n
		outside := n.dot(d) < 0
		if !outside {
			n = n.scale(-1)
		}
		if m.waves > 0 {
			footprint := h.t * s.cone / max(.001, -n.dot(d))
			n = vrWaves(n, p, s.view.time, m.waves, footprint)
			if n.dot(d) > 0 {
				n = h.n
				if !outside {
					n = n.scale(-1)
				}
			}
		}
		if s.view.fog > 0 {
			trans := math.Exp(-s.view.fog * h.t)
			result = result.plus(throughput.mul(s.environment(d)).scale(1 - trans))
			throughput = throughput.scale(trans)
		}
		f0 := vrWhite.scale(.04).mix(m.base, m.metal)
		if m.ior > 0 {
			f := (m.ior - 1) / (m.ior + 1)
			f0 = vrWhite.scale(f * f)
		}
		result = result.plus(throughput.mul(s.direct(p, n, d.scale(-1), m, f0)))
		fresnel := f0.mix(vrWhite, vrFresnel(-n.dot(d)))
		reflected := d.reflect(n).unit()
		next := reflected
		if m.ior > 0 {
			ratio := m.ior
			if outside {
				ratio = 1 / ratio
			}
			c := -n.dot(d)
			radicand := 1 - ratio*ratio*(1-c*c)
			if radicand >= 0 {
				// Follow transmission. Use the sky for the secondary
				// reflection lobe, keeping path cost linear in bounces.
				result = result.plus(throughput.mul(fresnel).mul(s.environment(reflected)))
				next = d.scale(ratio).plus(n.scale(ratio*c - math.Sqrt(radicand))).unit()
				throughput = throughput.mul(vrWhite.sub(fresnel)).mul(m.base)
			}
		} else {
			throughput = throughput.mul(fresnel).scale((1 - m.rough*.65) * (1 - m.rough*.65))
		}
		if throughput.max() < .002 {
			break
		}
		if bounce == s.view.bounces {
			result = result.plus(throughput.mul(s.environment(next)))
			break
		}
		o = p.plus(next.scale(4 * vrEps))
		d = next
	}
	return result, depth, id
}

type vrSample struct {
	dx, dy float64
	lens   vrVec
}

func vrSamples(cam vrView) []vrSample {
	n := cam.samples
	samples := make([]vrSample, n)
	if n == 1 {
		samples[0] = vrSample{.5, .5, vrVec{}}
		return samples
	}
	// Fixed stratified camera samples. An even count pairs opposite
	// aperture points. Reuse across frames to avoid stochastic flicker.
	for i := range samples {
		u := (float64(i) + .5) / float64(n)
		v := 0.
		for j, b := i, .5; j > 0; j, b = j/2, b*.5 {
			v += float64(j%2) * b
		}
		v = math.Mod(v+.5/float64(n), 1)
		phi := float64(i/2) * 2.399963229728653
		radius := cam.aperture * math.Sqrt(float64(i/2*2+1)/float64(n))
		if i%2 == 1 {
			radius = -radius
		}
		sa, ca := math.Sincos(phi)
		lens := cam.right.scale(ca * radius).plus(cam.up.scale(sa * radius))
		samples[i] = vrSample{u, v, lens}
	}
	return samples
}
func vrDisplay(v float64) float64 {
	// Linear until the shoulder, then compress radiance continuously.
	if v > .65 {
		v = 1 - .35/(1+(v-.65)/.35)
	}
	return 255 * math.Sqrt(clamp01(v))
}
func vrPixel(s *vrScene, x, y, w, h int, samples []vrSample) (vrVec, float64, float64) {
	c := &s.view
	size := 2 * c.tan / float64(h)
	sum := vrVec{}
	id, distance := 0., 0.
	for i, sample := range samples {
		dx, dy := (float64(x)+sample.dx-float64(w)*.5)*size, (float64(h)*.5-float64(y)-sample.dy)*size
		d := c.forward.plus(c.right.scale(dx)).plus(c.up.scale(dy))
		origin := c.eye.plus(sample.lens)
		d = d.scale(c.focus).sub(sample.lens).unit()
		color, depth, key := s.radiance(origin, d)
		sum = sum.plus(color)
		if i == 0 {
			id, distance = key, depth
		}
	}
	return sum.scale(c.exposure / float64(len(samples))), distance, id
}

func visionTrace(a []Val) Val {
	w, h := vrNat(a[0].num(), 1, 1920), vrNat(a[1].num(), 1, 1920)
	tw, th := vrNat(a[3].num(), 1, 2048), vrNat(a[4].num(), 1, 2048)
	tex := vrNumbers(a[2], tw*th*3)
	c := vrCamera(a[5])
	s := vrScene{view: c, objects: vrShapes(a[6]), tw: tw, th: th, cone: 2 * c.tan / float64(h)}
	lamps := *a[7].list()
	vrNeed(len(lamps) <= 8)
	for _, entry := range lamps {
		s.lights = append(s.lights, vrParseLight(entry))
	}
	rays := w * h * c.samples
	vrNeed(w*h <= 2097152 && rays <= 16000000 && rays*(c.bounces+1)*(len(s.objects)+1)*(len(lamps)+1) <= 4_000_000_000)
	s.texture = make([]vrVec, tw*th)
	for i := range s.texture {
		color := vrXYZ(tex, i*3).scale(1. / 255)
		vrNeed(color.x >= 0 && color.y >= 0 && color.z >= 0 && color.max() <= 1)
		s.texture[i] = color.mul(color)
	}
	samples := vrSamples(c)
	rgb, bright := make([]float64, w*h*3), make([]float64, w*h*3)
	var depth, ids []float64
	if c.aux {
		depth = make([]float64, w*h)
		ids = make([]float64, w*h)
	}
	workers := min(h, 6, runtime.GOMAXPROCS(0))
	var wg sync.WaitGroup
	for task := 0; task < workers; task++ {
		wg.Add(1)
		go func(start int) {
			defer wg.Done()
			for y := start; y < h; y += workers {
				for x := 0; x < w; x++ {
					v, t, id := vrPixel(&s, x, y, w, h, samples)
					at := y*w + x
					rgb[3*at] = vrDisplay(v.x)
					rgb[3*at+1] = vrDisplay(v.y)
					rgb[3*at+2] = vrDisplay(v.z)
					strength := 255 * clamp01((v.max()-.65)*.7) / max(.001, v.max())
					bright[3*at] = v.x * strength
					bright[3*at+1] = v.y * strength
					bright[3*at+2] = v.z * strength
					if c.aux {
						depth[at], ids[at] = t, id
					}
				}
			}
		}(task)
	}
	wg.Wait()
	result := listval()
	for _, field := range [][]float64{rgb, bright, depth, ids} {
		*result.L = append(*result.L, Val{K: 1, A: field})
	}
	return result
}
