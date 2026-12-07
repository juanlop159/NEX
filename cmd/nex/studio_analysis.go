package main

import (
	"math"
	"math/cmplx"
)

// Audio analysis: spectrum bands, loudness envelope and onsets, so that
// pictures can be driven by the sound they accompany.

const fftSize = 2048

func fftInPlace(a []complex128) {
	n := len(a)
	for i, j := 1, 0; i < n; i++ {
		bit := n >> 1
		for ; j&bit != 0; bit >>= 1 {
			j ^= bit
		}
		j ^= bit
		if i < j {
			a[i], a[j] = a[j], a[i]
		}
	}
	for l := 2; l <= n; l <<= 1 {
		w := cmplx.Exp(complex(0, -2*math.Pi/float64(l)))
		for i := 0; i < n; i += l {
			wn := complex(1, 0)
			for k := 0; k < l/2; k++ {
				u, v := a[i+k], a[i+k+l/2]*wn
				a[i+k], a[i+k+l/2] = u+v, u-v
				wn *= w
			}
		}
	}
}

func monoOf(x []float64) []float64 {
	m := make([]float64, len(x)/2)
	for i := range m {
		m[i] = (x[i*2] + x[i*2+1]) / 2
	}
	return m
}

// magnitudes returns |X[k]|/(N/4) for one Hann-windowed frame: a full-scale
// sine on a bin reads about 1.
func magnitudes(m []float64, start int) []float64 {
	buf := make([]complex128, fftSize)
	for i := 0; i < fftSize; i++ {
		w := 0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/float64(fftSize))
		buf[i] = complex(m[start+i]*w, 0)
	}
	fftInPlace(buf)
	out := make([]float64, fftSize/2)
	for k := range out {
		out[k] = cmplx.Abs(buf[k]) / (float64(fftSize) / 4)
	}
	return out
}

func bandEdges(rate float64, nb int) []float64 {
	lo, hi := 40.0, math.Min(16000, 0.45*rate)
	e := make([]float64, nb+1)
	for i := range e {
		e[i] = lo * math.Pow(hi/lo, float64(i)/float64(nb))
	}
	return e
}

func analysisBuiltin(s string, a []Val) Val {
	switch s {
	case "audio_bands":
		// (samples, rate, hop, bands) -> frames * bands dB values, frame-major.
		rate, hop, nb := a[1].int(), a[2].int(), a[3].int()
		x := studioStereo(a[0], rate)
		if hop < 64 || hop > 100000 || nb < 1 || nb > 64 {
			fail("invalid analysis parameters")
		}
		m := monoOf(x)
		frames := 0
		if len(m) >= fftSize {
			frames = (len(m)-fftSize)/hop + 1
		}
		edges := bandEdges(float64(rate), nb)
		out := make([]float64, frames*nb)
		for f := 0; f < frames; f++ {
			mag := magnitudes(m, f*hop)
			for b := 0; b < nb; b++ {
				var e float64
				for k := 1; k < fftSize/2; k++ {
					fr := float64(k) * float64(rate) / fftSize
					if fr >= edges[b] && fr < edges[b+1] {
						e += mag[k] * mag[k]
					}
				}
				out[f*nb+b] = 10 * math.Log10(e+1e-12)
			}
		}
		return Val{A: out, K: 1}
	case "audio_envelope":
		// (samples, rate, hop) -> RMS dBFS of the stereo mix over 2*hop samples, one value per hop.
		rate, hop := a[1].int(), a[2].int()
		x := studioStereo(a[0], rate)
		if hop < 16 || hop > 100000 {
			fail("invalid analysis parameters")
		}
		n := len(x) / 2
		cnt := n / hop
		out := make([]float64, cnt)
		for i := 0; i < cnt; i++ {
			s0, s1 := i*hop, min(n, i*hop+2*hop)
			var e float64
			for j := s0; j < s1; j++ {
				e += x[j*2]*x[j*2] + x[j*2+1]*x[j*2+1]
			}
			e /= float64(2 * (s1 - s0))
			out[i] = 10 * math.Log10(e+1e-12)
		}
		return Val{A: out, K: 1}
	case "audio_onsets":
		// (samples, rate, hop, strictness) -> times in seconds of detected onsets.
		rate, hop := a[1].int(), a[2].int()
		x := studioStereo(a[0], rate)
		sens := a[3].num()
		if hop < 64 || hop > 100000 || !(sens >= 0 && sens <= 10) {
			fail("invalid analysis parameters")
		}
		m := monoOf(x)
		if len(m) < fftSize {
			return Val{A: []float64{}, K: 1}
		}
		frames := (len(m)-fftSize)/hop + 1
		flux := fluxOf(m, rate, hop)
		// adaptive threshold: local mean plus (2 + strictness) standard deviations over
		// about one second, plus a floor so silence never fires; peaks must be local maxima and at
		// least 80 ms apart.
		win := int(math.Max(2, float64(rate)/float64(hop)/2))
		minGap := int(math.Max(1, 0.08*float64(rate)/float64(hop)))
		var out []float64
		last := -1 << 30
		for f := 1; f < frames-1; f++ {
			lo, hi := max(0, f-win), min(frames-1, f+win)
			var mean, sq float64
			for j := lo; j <= hi; j++ {
				mean += flux[j]
			}
			mean /= float64(hi - lo + 1)
			for j := lo; j <= hi; j++ {
				sq += (flux[j] - mean) * (flux[j] - mean)
			}
			sd := math.Sqrt(sq / float64(hi-lo+1))
			thr := mean + (2+sens)*sd + 0.5
			if flux[f] > thr && flux[f] >= flux[f-1] && flux[f] > flux[f+1] && f-last >= minGap {
				out = append(out, float64(f*hop+fftSize/2)/float64(rate))
				last = f
			}
		}
		if out == nil {
			out = []float64{}
		}
		return Val{A: out, K: 1}
	}
	return listenBuiltin(s, a)
}

// fluxOf is the onset strength: the summed positive change of the log-compressed
// spectrum below 8 kHz from one frame to the next. Frame 0 is 0.
func fluxOf(m []float64, rate, hop int) []float64 {
	if len(m) < fftSize {
		return []float64{}
	}
	frames := (len(m)-fftSize)/hop + 1
	prev := make([]float64, fftSize/2)
	flux := make([]float64, frames)
	kmax := int(math.Min(float64(fftSize/2-1), 8000*fftSize/float64(rate)))
	for f := 0; f < frames; f++ {
		mag := magnitudes(m, f*hop)
		var fl float64
		for k := 1; k <= kmax; k++ {
			l := math.Log1p(100 * mag[k])
			if f > 0 && l > prev[k] {
				fl += l - prev[k]
			}
			prev[k] = l
		}
		flux[f] = fl
	}
	return flux
}

const chromaSize = 8192

func listenBuiltin(s string, a []Val) Val {
	switch s {
	case "audio_flux":
		// (samples, rate, hop) -> onset strength, one value per frame of 2048 samples.
		rate, hop := a[1].int(), a[2].int()
		x := studioStereo(a[0], rate)
		if hop < 64 || hop > 100000 {
			fail("invalid analysis parameters")
		}
		return Val{A: fluxOf(monoOf(x), rate, hop), K: 1}
	case "audio_chroma":
		// (samples, rate, hop, a4) -> frames * 12 energies, pitch class 0 = C, from an
		// 8192-sample Hann frame; each bin from C2 to C7 goes to its nearest semitone.
		rate, hop := a[1].int(), a[2].int()
		x := studioStereo(a[0], rate)
		a4 := a[3].num()
		if hop < 64 || hop > 100000 || !(a4 >= 300 && a4 <= 600) {
			fail("invalid analysis parameters")
		}
		m := monoOf(x)
		frames := 0
		if len(m) >= chromaSize {
			frames = (len(m)-chromaSize)/hop + 1
		}
		lo, hi := a4*math.Pow(2, (36-69)/12.0), a4*math.Pow(2, (96-69)/12.0)
		pcs := make([]int, chromaSize/2)
		for k := range pcs {
			fr := float64(k) * float64(rate) / chromaSize
			pcs[k] = -1
			if fr >= lo && fr < hi {
				n := int(math.Round(69 + 12*math.Log2(fr/a4)))
				pcs[k] = ((n % 12) + 12) % 12
			}
		}
		out := make([]float64, frames*12)
		buf := make([]complex128, chromaSize)
		for f := 0; f < frames; f++ {
			for i := 0; i < chromaSize; i++ {
				w := 0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/float64(chromaSize))
				buf[i] = complex(m[f*hop+i]*w, 0)
			}
			fftInPlace(buf)
			for k, pc := range pcs {
				if pc >= 0 {
					mg := cmplx.Abs(buf[k]) / (chromaSize / 4)
					out[f*12+pc] += mg * mg
				}
			}
		}
		return Val{A: out, K: 1}
	}
	return colorBuiltin(s, a)
}
