package main

// Studio kernels: whole-image operations that would take minutes per frame in
// the interpreter. Every kernel is a pure function of its arguments (it
// returns a new array and never mutates its inputs) and has a reference
// implementation written in NEX (tests/studio.nex) that the test suite
// compares against on small images.

import (
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
)

const studioMaxSide = 4000

var studioArities = map[string]int{
	"img_raster": 5,
	"img_surface": 7,
	"img_regrain": 8,
	"img_splat": 6,
	"ray_dome": 5,
	"ray_emit": 3,
	"img_gauss_plane": 4,
	"img_open_plane": 5,
	"img_log_moments": 4,
	"img_detail_band": 7,
	"tensor_pack_f32": 1,
	"image_read": 1,
	"img_scale":  5,
	"img_blur":   4,
	"img_blend":  4,
	"img_grade":  5,
	"img_noise":  5,
	"img_gradient": 9,
	"img_displace": 5,
	"img_affine": 11,
	"img_mix":    3,
	"img_threshold": 3,
	"img_chroma": 5,
	"image_read_rgba": 1,
	"png_rgba":        4,
	"img_alpha_split": 3,
	"img_alpha_join":  2,
	"img_gauss":       4,
	"img_morph":       5,
	"img_median":      1,
	"img_motion":      6,
	"img_motion_field": 7,
	"wav_read":         1,
	"audio_biquad":     6,
	"audio_compress":   8,
	"audio_limit":      4,
	"audio_lufs":       2,
	"audio_bands":      4,
	"audio_envelope":   3,
	"audio_onsets":     4,
	"img_levels":       6,
	"img_curve":        2,
	"img_cdl":          11,
	"img_hsl":          7,
	"lut_read_cube":    1,
	"img_lut":          3,
	"img_unsharp":      6,
	"img_chroma_key":   7,
	"audio_voice":      5,
	"audio_mix":        5,
	"audio_bus":        3,
	"audio_flux":       3,
	"audio_chroma":     4,
	"audio_delay":      8,
	"audio_reverb":     7,
	"audio_gate":       8,
	"audio_gate2":      11,
	"audio_convolve":   5,
	"audio_modfx":      9,
}

func studioImage(a Val, w, h int) []float64 {
	px := a.arr()
	if w <= 0 || h <= 0 || w > studioMaxSide || h > studioMaxSide || len(px) != w*h*3 {
		fail("invalid image dimensions")
	}
	return px
}

func clamp01(x float64) float64 {
	if !(x > 0) { // also maps NaN to 0
		return 0
	}
	if x > 1 {
		return 1
	}
	return x
}

func studioBuiltin(s string, a []Val) Val {
	switch s {
	case "img_gauss_plane":
		return studioPlane(a[0].arr(),a[1].int(),a[2].int(),a[3].num())
	case "img_open_plane":
		return studioOpen(a[0].arr(), a[1].int(), a[2].int(), a[3].int(), a[4].int())
	case "img_log_moments":
		return studioLogMoments(a[0].arr(),a[1].int(),a[2].int(),a[3].num())
	case "img_detail_band":
		return studioBand(a[0].arr(),a[1].int(),a[2].int(),a[3].num(),a[4].num(),a[5].num(),a[6].num())
	case "img_regrain":
		return studioRegrain(a[0].arr(), a[1].int(), a[2].int(), a[3].arr(), a[4].int(), a[5].int(), a[6].arr(), a[7].num())
	case "img_surface":
		return studioSurface(a[0].arr(), a[1].int(), a[2].int(), a[3].arr(), a[4].int(), a[5].int(), a[6].arr())
	case "img_splat":
		return studioSplat(a[0].arr(), a[1].int(), a[2].int(), a[3].int(), a[4].int(), a[5].arr())
	case "ray_dome":
		return studioDome(a[0].arr(), a[1].arr(), a[2].arr(), a[3].num(), a[4].num())
	case "ray_emit":
		return studioEmit(a[0].arr(), a[1].arr(), a[2].arr())
	case "img_raster":
		return studioRaster(a[0].int(), a[1].int(), a[2].arr(), a[3].int(), a[4].arr())
	case "tensor_pack_f32":
		return packFloat32(a[0].arr())
	case "image_read":
		f, e := os.Open(a[0].str())
		if e != nil {
			fail("%v", e)
		}
		defer f.Close()
		cfg, _, e := image.DecodeConfig(f)
		if e != nil {
			fail("image_read: %v", e)
		}
		if cfg.Width <= 0 || cfg.Height <= 0 || cfg.Width > studioMaxSide || cfg.Height > studioMaxSide {
			fail("image_read: image too large")
		}
		if _, e = f.Seek(0, 0); e != nil {
			fail("%v", e)
		}
		img, _, e := image.Decode(f)
		if e != nil {
			fail("image_read: %v", e)
		}
		b := img.Bounds()
		w, h := b.Dx(), b.Dy()
		px := make([]float64, w*h*3)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				r, g, bl, al := img.At(b.Min.X+x, b.Min.Y+y).RGBA() // premultiplied, 16 bit
				_ = al
				p := (y*w + x) * 3
				// premultiplied over black is exactly the composite on black
				px[p], px[p+1], px[p+2] = math.Round(float64(r)*255/65535), math.Round(float64(g)*255/65535), math.Round(float64(bl)*255/65535)
			}
		}
		l := listval()
		*l.list() = append(*l.list(), number(float64(w)), number(float64(h)), Val{A: px, K: 1})
		return l
	case "img_scale":
		w, h, nw, nh := a[1].int(), a[2].int(), a[3].int(), a[4].int()
		src := studioImage(a[0], w, h)
		if nw <= 0 || nh <= 0 || nw > studioMaxSide || nh > studioMaxSide {
			fail("invalid image dimensions")
		}
		dst := make([]float64, nw*nh*3)
		for y := 0; y < nh; y++ {
			fy := (float64(y)+0.5)*float64(h)/float64(nh) - 0.5
			y0 := int(math.Floor(fy))
			ty := fy - float64(y0)
			y1 := y0 + 1
			if y0 < 0 {
				y0 = 0
			}
			if y1 < 0 {
				y1 = 0
			}
			if y0 > h-1 {
				y0 = h - 1
			}
			if y1 > h-1 {
				y1 = h - 1
			}
			for x := 0; x < nw; x++ {
				fx := (float64(x)+0.5)*float64(w)/float64(nw) - 0.5
				x0 := int(math.Floor(fx))
				tx := fx - float64(x0)
				x1 := x0 + 1
				if x0 < 0 {
					x0 = 0
				}
				if x1 < 0 {
					x1 = 0
				}
				if x0 > w-1 {
					x0 = w - 1
				}
				if x1 > w-1 {
					x1 = w - 1
				}
				for c := 0; c < 3; c++ {
					top := src[(y0*w+x0)*3+c]*(1-tx) + src[(y0*w+x1)*3+c]*tx
					bot := src[(y1*w+x0)*3+c]*(1-tx) + src[(y1*w+x1)*3+c]*tx
					dst[(y*nw+x)*3+c] = top*(1-ty) + bot*ty
				}
			}
		}
		return Val{A: dst, K: 1}
	case "img_blur":
		w, h, r := a[1].int(), a[2].int(), a[3].int()
		src := studioImage(a[0], w, h)
		if r < 0 || r > 400 {
			fail("blur radius out of bounds")
		}
		out := make([]float64, len(src))
		copy(out, src)
		if r == 0 {
			return Val{A: out, K: 1}
		}
		line := make([]float64, max(w, h))
		tmp := make([]float64, max(w, h))
		for pass := 0; pass < 3; pass++ {
			for c := 0; c < 3; c++ {
				for y := 0; y < h; y++ { // horizontal
					for x := 0; x < w; x++ {
						line[x] = out[(y*w+x)*3+c]
					}
					boxLine(line[:w], tmp[:w], r)
					for x := 0; x < w; x++ {
						out[(y*w+x)*3+c] = tmp[x]
					}
				}
				for x := 0; x < w; x++ { // vertical
					for y := 0; y < h; y++ {
						line[y] = out[(y*w+x)*3+c]
					}
					boxLine(line[:h], tmp[:h], r)
					for y := 0; y < h; y++ {
						out[(y*w+x)*3+c] = tmp[y]
					}
				}
			}
		}
		return Val{A: out, K: 1}
	case "img_blend":
		dst, src := a[0].arr(), a[1].arr()
		mode, op := a[2].int(), a[3].num()
		if len(dst) != len(src) || len(dst)%3 != 0 || mode < 0 || mode > 6 || !(op >= 0 && op <= 1) {
			fail("invalid blend")
		}
		out := make([]float64, len(dst))
		for i := range dst {
			x, y := clamp01(dst[i]/255), clamp01(src[i]/255)
			var m float64
			switch mode {
			case 0:
				m = y
			case 1:
				m = math.Min(1, x+y)
			case 2:
				m = x * y
			case 3:
				m = 1 - (1-x)*(1-y)
			case 4:
				if x < 0.5 {
					m = 2 * x * y
				} else {
					m = 1 - 2*(1-x)*(1-y)
				}
			case 5:
				m = (1-2*y)*x*x + 2*y*x
			case 6:
				m = math.Abs(x - y)
			}
			out[i] = (x + (m-x)*op) * 255
		}
		return Val{A: out, K: 1}
	case "img_grade":
		n := len(a[0].arr())
		if n%3 != 0 {
			fail("invalid image dimensions")
		}
		src := a[0].arr()
		ex, ct, sat, gm := a[1].num(), a[2].num(), a[3].num(), a[4].num()
		if math.IsNaN(ex+ct+sat+gm) || math.IsInf(ex+ct+sat+gm, 0) || gm <= 0 || ex < -10 || ex > 10 {
			fail("invalid grade")
		}
		gain := math.Pow(2, ex)
		out := make([]float64, n)
		for i := 0; i < n; i += 3 {
			var c [3]float64
			for k := 0; k < 3; k++ {
				c[k] = (src[i+k]/255*gain-0.5)*ct + 0.5
			}
			lum := 0.2126*c[0] + 0.7152*c[1] + 0.0722*c[2]
			for k := 0; k < 3; k++ {
				v := clamp01(lum + (c[k]-lum)*sat)
				out[i+k] = math.Pow(v, 1/gm) * 255
			}
		}
		return Val{A: out, K: 1}
	}
	return studioBuiltin2(s, a)
}

// boxLine: running-sum box filter of radius r with clamped edges.
func boxLine(in, out []float64, r int) {
	n := len(in)
	at := func(i int) float64 {
		if i < 0 {
			i = 0
		}
		if i > n-1 {
			i = n - 1
		}
		return in[i]
	}
	var sum float64
	for i := -r; i <= r; i++ {
		sum += at(i)
	}
	k := float64(2*r + 1)
	for i := 0; i < n; i++ {
		out[i] = sum / k
		sum += at(i+r+1) - at(i-r)
	}
}

func studioMerge(m map[string]int) map[string]int {
	for k, v := range studioArities {
		m[k] = v
	}
	for k, v := range vectorArities {
		m[k] = v
	}
	return m
}
