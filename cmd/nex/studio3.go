package main

import (
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"sort"
)

// Third batch: alpha, masks, true Gaussian, temporal median, motion blur.
// RGBA arrays are w*h*4 numbers (0..255), colour NOT premultiplied.

func studioRGBA(a Val, w, h int) []float64 {
	px := a.arr()
	if w <= 0 || h <= 0 || w > studioMaxSide || h > studioMaxSide || len(px) != w*h*4 {
		fail("invalid image dimensions")
	}
	return px
}

func byteOf(x float64) uint8 {
	if !(x > 0) {
		return 0
	}
	if x >= 255 {
		return 255
	}
	return uint8(math.Round(x))
}

func studioBuiltin3(s string, a []Val) Val {
	switch s {
	case "image_read_rgba":
		f, e := os.Open(a[0].str())
		if e != nil {
			fail("%v", e)
		}
		defer f.Close()
		cfg, _, e := image.DecodeConfig(f)
		if e != nil {
			fail("image_read_rgba: %v", e)
		}
		if cfg.Width <= 0 || cfg.Height <= 0 || cfg.Width > studioMaxSide || cfg.Height > studioMaxSide {
			fail("image_read_rgba: image too large")
		}
		if _, e = f.Seek(0, 0); e != nil {
			fail("%v", e)
		}
		img, _, e := image.Decode(f)
		if e != nil {
			fail("image_read_rgba: %v", e)
		}
		b := img.Bounds()
		w, h := b.Dx(), b.Dy()
		px := make([]float64, w*h*4)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				c := color.NRGBAModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA)
				p := (y*w + x) * 4
				px[p], px[p+1], px[p+2], px[p+3] = float64(c.R), float64(c.G), float64(c.B), float64(c.A)
			}
		}
		l := listval()
		*l.list() = append(*l.list(), number(float64(w)), number(float64(h)), Val{A: px, K: 1})
		return l
	case "png_rgba":
		w, h := a[1].int(), a[2].int()
		px := studioRGBA(a[3], w, h)
		img := image.NewNRGBA(image.Rect(0, 0, w, h))
		for i := 0; i < w*h; i++ {
			img.Pix[i*4], img.Pix[i*4+1], img.Pix[i*4+2], img.Pix[i*4+3] = byteOf(px[i*4]), byteOf(px[i*4+1]), byteOf(px[i*4+2]), byteOf(px[i*4+3])
		}
		f, e := os.Create(a[0].str())
		if e != nil {
			fail("%v", e)
		}
		defer f.Close()
		if e = png.Encode(f, img); e != nil {
			fail("%v", e)
		}
		return number(0)
	case "img_alpha_split":
		w, h := a[1].int(), a[2].int()
		px := studioRGBA(a[0], w, h)
		rgb := make([]float64, w*h*3)
		mk := make([]float64, w*h*3)
		for i := 0; i < w*h; i++ {
			rgb[i*3], rgb[i*3+1], rgb[i*3+2] = px[i*4], px[i*4+1], px[i*4+2]
			mk[i*3], mk[i*3+1], mk[i*3+2] = px[i*4+3], px[i*4+3], px[i*4+3]
		}
		l := listval()
		*l.list() = append(*l.list(), Val{A: rgb, K: 1}, Val{A: mk, K: 1})
		return l
	case "img_alpha_join":
		rgb, mk := a[0].arr(), a[1].arr()
		if len(rgb) != len(mk) || len(rgb)%3 != 0 {
			fail("invalid image dimensions")
		}
		n := len(rgb) / 3
		out := make([]float64, n*4)
		for i := 0; i < n; i++ {
			out[i*4], out[i*4+1], out[i*4+2], out[i*4+3] = rgb[i*3], rgb[i*3+1], rgb[i*3+2], mk[i*3]
		}
		return Val{A: out, K: 1}
	case "img_gauss":
		w, h := a[1].int(), a[2].int()
		src := studioImage(a[0], w, h)
		sg := a[3].num()
		if !(sg >= 0 && sg <= 200) {
			fail("invalid sigma")
		}
		out := make([]float64, len(src))
		copy(out, src)
		if sg == 0 {
			return Val{A: out, K: 1}
		}
		r := int(math.Ceil(3 * sg))
		kern := make([]float64, 2*r+1)
		var tot float64
		for i := -r; i <= r; i++ {
			kern[i+r] = math.Exp(-float64(i*i) / (2 * sg * sg))
			tot += kern[i+r]
		}
		for i := range kern {
			kern[i] /= tot
		}
		line := make([]float64, max(w, h))
		tmp := make([]float64, max(w, h))
		conv := func(n int) {
			for i := 0; i < n; i++ {
				var acc float64
				for k := -r; k <= r; k++ {
					j := i + k
					if j < 0 {
						j = 0
					}
					if j > n-1 {
						j = n - 1
					}
					acc += line[j] * kern[k+r]
				}
				tmp[i] = acc
			}
		}
		for c := 0; c < 3; c++ {
			for y := 0; y < h; y++ {
				for x := 0; x < w; x++ {
					line[x] = out[(y*w+x)*3+c]
				}
				conv(w)
				for x := 0; x < w; x++ {
					out[(y*w+x)*3+c] = tmp[x]
				}
			}
			for x := 0; x < w; x++ {
				for y := 0; y < h; y++ {
					line[y] = out[(y*w+x)*3+c]
				}
				conv(h)
				for y := 0; y < h; y++ {
					out[(y*w+x)*3+c] = tmp[y]
				}
			}
		}
		return Val{A: out, K: 1}
	case "img_morph":
		w, h := a[1].int(), a[2].int()
		src := studioImage(a[0], w, h)
		r, mode := a[3].int(), a[4].int()
		if r < 0 || r > 400 || (mode != 0 && mode != 1) {
			fail("invalid morphology")
		}
		out := make([]float64, len(src))
		copy(out, src)
		pick := func(x, y float64) float64 {
			if mode == 0 {
				return math.Min(x, y)
			}
			return math.Max(x, y)
		}
		line := make([]float64, max(w, h))
		for c := 0; c < 3; c++ {
			for y := 0; y < h; y++ {
				for x := 0; x < w; x++ {
					line[x] = out[(y*w+x)*3+c]
				}
				for x := 0; x < w; x++ {
					v := line[x]
					for k := max(0, x-r); k <= min(w-1, x+r); k++ {
						v = pick(v, line[k])
					}
					out[(y*w+x)*3+c] = v
				}
			}
			for x := 0; x < w; x++ {
				for y := 0; y < h; y++ {
					line[y] = out[(y*w+x)*3+c]
				}
				for y := 0; y < h; y++ {
					v := line[y]
					for k := max(0, y-r); k <= min(h-1, y+r); k++ {
						v = pick(v, line[k])
					}
					out[(y*w+x)*3+c] = v
				}
			}
		}
		return Val{A: out, K: 1}
	case "img_median":
		l := *a[0].list()
		if len(l) < 1 || len(l) > 512 {
			fail("img_median needs 1 to 512 images")
		}
		first := l[0].arr()
		for _, v := range l {
			if len(v.arr()) != len(first) {
				fail("img_median: images differ in size")
			}
		}
		out := make([]float64, len(first))
		col := make([]float64, len(l))
		for i := range first {
			for j, v := range l {
				col[j] = v.arr()[i]
			}
			sort.Float64s(col)
			n := len(col)
			if n%2 == 1 {
				out[i] = col[n/2]
			} else {
				out[i] = (col[n/2-1] + col[n/2]) / 2
			}
		}
		return Val{A: out, K: 1}
	case "img_motion":
		w, h := a[1].int(), a[2].int()
		src := studioImage(a[0], w, h)
		dx, dy, n := a[3].num(), a[4].num(), a[5].int()
		if math.IsNaN(dx+dy) || math.Abs(dx) > 10000 || math.Abs(dy) > 10000 || n < 1 || n > 256 {
			fail("invalid motion blur")
		}
		out := make([]float64, len(src))
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				for c := 0; c < 3; c++ {
					var acc float64
					for i := 0; i < n; i++ {
						t := 0.0
						if n > 1 {
							t = float64(i)/float64(n-1) - 0.5
						}
						acc += sampleBilinear(src, w, h, float64(x)+0.5+dx*t, float64(y)+0.5+dy*t, c)
					}
					out[(y*w+x)*3+c] = acc / float64(n)
				}
			}
		}
		return Val{A: out, K: 1}
	case "img_motion_field":
		w, h := a[1].int(), a[2].int()
		src := studioImage(a[0], w, h)
		fx, fy := studioImage(a[3], w, h), studioImage(a[4], w, h)
		k, n := a[5].num(), a[6].int()
		if math.IsNaN(k) || math.Abs(k) > 10000 || n < 1 || n > 256 {
			fail("invalid motion blur")
		}
		out := make([]float64, len(src))
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				p := (y*w + x) * 3
				dx := (clamp01(fx[p]/255) - 0.5) * k
				dy := (clamp01(fy[p]/255) - 0.5) * k
				for c := 0; c < 3; c++ {
					var acc float64
					for i := 0; i < n; i++ {
						t := 0.0
						if n > 1 {
							t = float64(i)/float64(n-1) - 0.5
						}
						acc += sampleBilinear(src, w, h, float64(x)+0.5+dx*t, float64(y)+0.5+dy*t, c)
					}
					out[p+c] = acc / float64(n)
				}
			}
		}
		return Val{A: out, K: 1}
	}
	fail("unknown studio builtin %s", s)
	return Val{}
}
