package main

import (
	"bufio"
	"math"
	"os"
	"strconv"
	"strings"
)

// Colour tools: levels, curves, ASC CDL, selective hue/saturation, 3D LUT, unsharp.

func rgbToHSL(r, g, b float64) (h, s, l float64) {
	mx, mn := math.Max(r, math.Max(g, b)), math.Min(r, math.Min(g, b))
	l = (mx + mn) / 2
	d := mx - mn
	if d == 0 {
		return 0, 0, l
	}
	if l > 0.5 {
		s = d / (2 - mx - mn)
	} else {
		s = d / (mx + mn)
	}
	switch mx {
	case r:
		h = (g - b) / d
		if g < b {
			h += 6
		}
	case g:
		h = (b-r)/d + 2
	default:
		h = (r-g)/d + 4
	}
	return h * 60, s, l
}

func hslToRGB(h, s, l float64) (float64, float64, float64) {
	if s == 0 {
		return l, l, l
	}
	var q float64
	if l < 0.5 {
		q = l * (1 + s)
	} else {
		q = l + s - l*s
	}
	p := 2*l - q
	f := func(t float64) float64 {
		t = math.Mod(t+360, 360) / 360
		switch {
		case t < 1.0/6:
			return p + (q-p)*6*t
		case t < 0.5:
			return q
		case t < 2.0/3:
			return p + (q-p)*(2.0/3-t)*6
		}
		return p
	}
	return f(h + 120), f(h), f(h - 120)
}

func colorBuiltin(s string, a []Val) Val {
	switch s {
	case "img_levels":
		// (img, in_black, in_white, gamma, out_black, out_white), values in 0..255
		src := a[0].arr()
		ib, iw, gm, ob, ow := a[1].num(), a[2].num(), a[3].num(), a[4].num(), a[5].num()
		if len(src)%3 != 0 || math.IsNaN(ib+iw+gm+ob+ow) || !(iw > ib) || ib < 0 || iw > 255 || !(gm > 0.01 && gm < 100) || ob < 0 || ow > 255 || ow < ob {
			fail("invalid levels")
		}
		out := make([]float64, len(src))
		for i, v := range src {
			t := clamp01((v - ib) / (iw - ib))
			t = math.Pow(t, 1/gm)
			out[i] = ob + t*(ow-ob)
		}
		return Val{A: out, K: 1}
	case "img_curve":
		// (img, lut): lut has 256 values (all channels) or 768 (R, G, B in turn); linear interpolation.
		src, lut := a[0].arr(), a[1].arr()
		if len(src)%3 != 0 || (len(lut) != 256 && len(lut) != 768) {
			fail("invalid curve")
		}
		out := make([]float64, len(src))
		for i, v := range src {
			base := 0
			if len(lut) == 768 {
				base = (i % 3) * 256
			}
			x := math.Max(0, math.Min(255, v))
			i0 := int(math.Floor(x))
			i1 := min(255, i0+1)
			t := x - float64(i0)
			out[i] = lut[base+i0]*(1-t) + lut[base+i1]*t
		}
		return Val{A: out, K: 1}
	case "img_cdl":
		// ASC CDL: out = clamp(in*slope + offset)^power, then saturation about Rec.709 luma.
		src := a[0].arr()
		var sl, of, pw [3]float64
		for c := 0; c < 3; c++ {
			sl[c], of[c], pw[c] = a[1+c].num(), a[4+c].num(), a[7+c].num()
			if math.IsNaN(sl[c]+of[c]+pw[c]) || sl[c] < 0 || sl[c] > 100 || math.Abs(of[c]) > 10 || !(pw[c] > 0.01 && pw[c] < 100) {
				fail("invalid cdl")
			}
		}
		sat := a[10].num()
		if len(src)%3 != 0 || math.IsNaN(sat) || sat < 0 || sat > 10 {
			fail("invalid cdl")
		}
		out := make([]float64, len(src))
		for i := 0; i < len(src); i += 3 {
			var c [3]float64
			for k := 0; k < 3; k++ {
				v := src[i+k]/255*sl[k] + of[k]
				if v < 0 {
					v = 0
				}
				c[k] = math.Pow(v, pw[k])
			}
			l := 0.2126*c[0] + 0.7152*c[1] + 0.0722*c[2]
			for k := 0; k < 3; k++ {
				out[i+k] = clamp01(l+(c[k]-l)*sat) * 255
			}
		}
		return Val{A: out, K: 1}
	case "img_hsl":
		// (img, hue_shift_deg, sat_mult, light_add, centre_deg, width_deg, feather_deg):
		// the change applies to hues within width/2 of centre, fading over feather degrees.
		src := a[0].arr()
		hs, sm, la, ce, wd, fe := a[1].num(), a[2].num(), a[3].num(), a[4].num(), a[5].num(), a[6].num()
		if len(src)%3 != 0 || math.IsNaN(hs+sm+la+ce+wd+fe) || sm < 0 || sm > 10 || math.Abs(la) > 1 || wd < 0 || wd > 360 || fe < 0 || fe > 180 {
			fail("invalid hsl")
		}
		out := make([]float64, len(src))
		for i := 0; i < len(src); i += 3 {
			h, sa, l := rgbToHSL(src[i]/255, src[i+1]/255, src[i+2]/255)
			d := math.Abs(math.Mod(h-ce+540, 360) - 180)
			w := 1.0
			if wd < 360 {
				switch {
				case d <= wd/2:
					w = 1
				case fe > 0 && d < wd/2+fe:
					w = 1 - (d-wd/2)/fe
				default:
					w = 0
				}
			}
			w *= math.Min(1, sa*4) // grey pixels have no hue to select
			nh := math.Mod(h+hs*w+720, 360)
			ns := clamp01(sa * (1 + (sm-1)*w))
			nl := clamp01(l + la*w)
			r, g, b := hslToRGB(nh, ns, nl)
			out[i], out[i+1], out[i+2] = r*255, g*255, b*255
		}
		return Val{A: out, K: 1}
	case "lut_read_cube":
		f, e := os.Open(a[0].str())
		if e != nil {
			fail("%v", e)
		}
		defer f.Close()
		size := 0
		var data []float64
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<20)
		for sc.Scan() {
			ln := strings.TrimSpace(sc.Text())
			if ln == "" || ln[0] == '#' {
				continue
			}
			fs := strings.Fields(ln)
			switch fs[0] {
			case "TITLE", "DOMAIN_MIN", "DOMAIN_MAX":
				if fs[0] != "TITLE" {
					for _, v := range fs[1:] {
						x, _ := strconv.ParseFloat(v, 64)
						if (fs[0] == "DOMAIN_MIN" && x != 0) || (fs[0] == "DOMAIN_MAX" && x != 1) {
							fail("lut_read_cube: only the 0..1 domain is supported")
						}
					}
				}
				continue
			case "LUT_1D_SIZE":
				fail("lut_read_cube: 1D LUTs are not supported")
			case "LUT_3D_SIZE":
				if len(fs) != 2 {
					fail("lut_read_cube: bad LUT_3D_SIZE")
				}
				n, e := strconv.Atoi(fs[1])
				if e != nil || n < 2 || n > 129 {
					fail("lut_read_cube: LUT_3D_SIZE must be 2 to 129")
				}
				size = n
				continue
			}
			if len(fs) != 3 {
				fail("lut_read_cube: bad line %q", ln)
			}
			for _, v := range fs {
				x, e := strconv.ParseFloat(v, 64)
				if e != nil || math.IsNaN(x) || math.IsInf(x, 0) {
					fail("lut_read_cube: bad number %q", v)
				}
				data = append(data, x)
			}
		}
		if size == 0 || len(data) != size*size*size*3 {
			fail("lut_read_cube: expected %d entries", size*size*size)
		}
		l := listval()
		*l.list() = append(*l.list(), number(float64(size)), Val{A: data, K: 1})
		return l
	case "img_lut":
		// (img, size, data): trilinear lookup, red varies fastest as in the .cube format.
		src, data := a[0].arr(), a[2].arr()
		n := a[1].int()
		if len(src)%3 != 0 || n < 2 || n > 129 || len(data) != n*n*n*3 {
			fail("invalid lut")
		}
		at := func(r, g, b, c int) float64 { return data[((b*n+g)*n+r)*3+c] }
		out := make([]float64, len(src))
		for i := 0; i < len(src); i += 3 {
			var f [3]float64
			var i0, i1 [3]int
			for k := 0; k < 3; k++ {
				x := clamp01(src[i+k]/255) * float64(n-1)
				i0[k] = int(math.Floor(x))
				i1[k] = min(n-1, i0[k]+1)
				f[k] = x - float64(i0[k])
			}
			for c := 0; c < 3; c++ {
				c00 := at(i0[0], i0[1], i0[2], c)*(1-f[0]) + at(i1[0], i0[1], i0[2], c)*f[0]
				c10 := at(i0[0], i1[1], i0[2], c)*(1-f[0]) + at(i1[0], i1[1], i0[2], c)*f[0]
				c01 := at(i0[0], i0[1], i1[2], c)*(1-f[0]) + at(i1[0], i0[1], i1[2], c)*f[0]
				c11 := at(i0[0], i1[1], i1[2], c)*(1-f[0]) + at(i1[0], i1[1], i1[2], c)*f[0]
				c0 := c00*(1-f[1]) + c10*f[1]
				c1 := c01*(1-f[1]) + c11*f[1]
				out[i+c] = clamp01(c0*(1-f[2])+c1*f[2]) * 255
			}
		}
		return Val{A: out, K: 1}
	case "img_unsharp":
		// (img, w, h, sigma, amount, threshold): img + amount * (img - gauss(img)) where |difference| exceeds threshold.
		w, h := a[1].int(), a[2].int()
		src := studioImage(a[0], w, h)
		sg, am, th := a[3].num(), a[4].num(), a[5].num()
		if math.IsNaN(sg+am+th) || sg < 0 || sg > 100 || am < 0 || am > 20 || th < 0 || th > 255 {
			fail("invalid unsharp")
		}
		blur := studioBuiltin3("img_gauss", []Val{a[0], a[1], a[2], number(sg)}).arr()
		out := make([]float64, len(src))
		for i := range src {
			d := src[i] - blur[i]
			if math.Abs(d) < th {
				d = 0
			}
			out[i] = math.Max(0, math.Min(255, src[i]+am*d))
		}
		return Val{A: out, K: 1}
	}
	return keyBuiltin(s, a)
}

// BT.709 chroma of an RGB triple in 0..1: (Cb, Cr) in about -0.5..0.5.
func chromaOf(r, g, b float64) (float64, float64, float64) {
	y := 0.2126*r + 0.7152*g + 0.0722*b
	return y, (b - y) / 1.8556, (r - y) / 1.5748
}

func keyBuiltin(s string, a []Val) Val {
	if s != "img_chroma_key" {
		fail("unknown studio builtin %s", s)
	}
	// (img, w, h, key, tolerance, softness, spill) -> [rgb, matte]
	// matte is a 3-channel image: 0 where the key colour is, 255 where the subject is, with a
	// smooth ramp between tolerance and tolerance+softness (distances in the Cb/Cr plane).
	// Spill suppression removes the key colour's component from the chroma of pixels
	// weighted by (spill * how keyed-ish they are), keeping luma.
	w, h := a[1].int(), a[2].int()
	src := studioImage(a[0], w, h)
	key := a[3].int()
	tol, soft, spill := a[4].num(), a[5].num(), a[6].num()
	if key < 0 || key > 0xFFFFFF || math.IsNaN(tol+soft+spill) || tol < 0 || tol > 1 || soft < 0 || soft > 1 || spill < 0 || spill > 1 {
		fail("invalid key")
	}
	kr, kg, kb := unpackRGB(key)
	_, kcb, kcr := chromaOf(kr/255, kg/255, kb/255)
	kn := math.Hypot(kcb, kcr)
	if kn < 0.02 {
		fail("the key colour has no chroma (it is grey)")
	}
	ucb, ucr := kcb/kn, kcr/kn
	rgb := make([]float64, len(src))
	mat := make([]float64, len(src))
	for i := 0; i < len(src); i += 3 {
		r, g, b := src[i]/255, src[i+1]/255, src[i+2]/255
		y, cb, cr := chromaOf(r, g, b)
		d := math.Hypot(cb-kcb, cr-kcr)
		var al float64
		switch {
		case d <= tol:
			al = 0
		case soft > 0 && d < tol+soft:
			t := (d - tol) / soft
			al = t * t * (3 - 2*t)
		default:
			al = 1
		}
		// spill: the part of the chroma that points toward the key, scaled
		proj := cb*ucb + cr*ucr
		if proj > 0 && spill > 0 {
			k := spill * proj
			cb -= k * ucb
			cr -= k * ucr
		}
		nr := y + 1.5748*cr
		nb := y + 1.8556*cb
		ng := (y - 0.2126*nr - 0.0722*nb) / 0.7152
		rgb[i], rgb[i+1], rgb[i+2] = clamp01(nr)*255, clamp01(ng)*255, clamp01(nb)*255
		mat[i], mat[i+1], mat[i+2] = al*255, al*255, al*255
	}
	l := listval()
	*l.list() = append(*l.list(), Val{A: rgb, K: 1}, Val{A: mat, K: 1})
	return l
}
