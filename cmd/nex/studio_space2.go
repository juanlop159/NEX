package main

import "math"

// SPACE 2: a gate with lookahead and a filtered sidechain, convolution with an impulse response by partitioned FFT, and a
// modulated delay (chorus and flanger). Samples are stereo-interleaved float64, like every other audio kernel.
//
// audio_gate is untouched on purpose: audio_gate2 with lookahead 0 and both filters off is bit for bit the same function.

// ---------------------------------------------------------------- gate with lookahead and a filtered sidechain

// fxButter2 filters one channel of an interleaved signal in place with a second order Butterworth section (the RBJ biquad at
// Q = 1/sqrt(2), the same coefficients as audio_biquad kinds 0 and 1). kind 0 is low-pass, 1 is high-pass.
func fxButter2(x []float64, c int, kind int, rate int, f float64) {
	b0, b1, b2, a1, a2 := biquadCoefs(kind, float64(rate), f, math.Sqrt2/2, 0)
	var x1, x2, y1, y2 float64
	for i := c; i < len(x); i += 2 {
		y := b0*x[i] + b1*x1 + b2*x2 - a1*y1 - a2*y2
		x2, x1, y2, y1 = x1, x[i], y1, y
		x[i] = y
	}
}

// fxGate2: fxGate with two additions. The level detector reads the sidechain after an optional high-pass and low-pass (12 dB per
// octave each, 0 means off), and the audio is delayed by `look` milliseconds while the detector is not, so the gate can open
// before the transient it opens for reaches the output. The output is `look` frames longer than the input: nothing is cut, and
// the sidechain is silent after its end. With look = 0, hp = 0 and lp = 0 the gain is the one fxGate computes, bit for bit.
func fxGate2(x, sc []float64, rate int, th, at, hold, rl, rangeDb, look, hp, lp float64) []float64 {
	ca := math.Exp(-1 / (float64(rate) * at / 1000))
	cr := math.Exp(-1 / (float64(rate) * rl / 1000))
	H := fxFrames(hold, rate)
	L := fxFrames(look, rate)
	closed := dbToLin(rangeDb)
	thl := dbToLin(th)
	det := sc
	if hp > 0 || lp > 0 {
		det = make([]float64, len(sc))
		copy(det, sc)
		for c := 0; c < 2; c++ {
			if hp > 0 {
				fxButter2(det, c, 1, rate, hp)
			}
			if lp > 0 {
				fxButter2(det, c, 0, rate, lp)
			}
		}
	}
	n := len(x) / 2
	out := make([]float64, (n+L)*2)
	gain := closed
	since := H + 1
	for t := 0; t < n+L; t++ {
		lvl := 0.0
		if t < n {
			lvl = math.Max(math.Abs(det[2*t]), math.Abs(det[2*t+1]))
		}
		if lvl >= thl {
			since = 0
		} else {
			since++
		}
		target := closed
		if since <= H {
			target = 1
		}
		if target > gain {
			gain = ca*gain + (1-ca)*target
		} else {
			gain = cr*gain + (1-cr)*target
		}
		if s := t - L; s >= 0 && s < n {
			out[2*t], out[2*t+1] = x[2*s]*gain, x[2*s+1]*gain
		}
	}
	return out
}

// ---------------------------------------------------------------- partitioned FFT convolution

type fftPlan struct {
	n   int
	tw  []complex128 // exp(-2 pi i k / n), k < n/2, each computed directly (no recurrence)
	rev []int32
}

func newFFTPlan(n int) *fftPlan {
	p := &fftPlan{n: n, tw: make([]complex128, n/2), rev: make([]int32, n)}
	for k := range p.tw {
		s, c := math.Sincos(-2 * math.Pi * float64(k) / float64(n))
		p.tw[k] = complex(c, s)
	}
	bits := 0
	for 1<<bits < n {
		bits++
	}
	for i := 0; i < n; i++ {
		r := 0
		for b := 0; b < bits; b++ {
			if i&(1<<b) != 0 {
				r |= 1 << (bits - 1 - b)
			}
		}
		p.rev[i] = int32(r)
	}
	return p
}

// forward transforms a in place (the sign of the exponent is negative); inverse = forward of the conjugate, scaled.
func (p *fftPlan) forward(a []complex128) {
	n := p.n
	for i := 0; i < n; i++ {
		if j := int(p.rev[i]); i < j {
			a[i], a[j] = a[j], a[i]
		}
	}
	for l := 2; l <= n; l <<= 1 {
		h := l / 2
		step := n / l
		for i := 0; i < n; i += l {
			for k := 0; k < h; k++ {
				u := a[i+k]
				v := a[i+k+h] * p.tw[k*step]
				a[i+k], a[i+k+h] = u+v, u-v
			}
		}
	}
}

func (p *fftPlan) inverse(a []complex128) {
	for i := range a {
		a[i] = complex(real(a[i]), -imag(a[i]))
	}
	p.forward(a)
	s := 1 / float64(p.n)
	for i := range a {
		a[i] = complex(real(a[i])*s, -imag(a[i])*s)
	}
}

const (
	convMinPart  = 64
	convMaxPart  = 32768
	convMaxIR    = 4000000  // frames
	convMaxTotal = 20000000 // frames of output, as every other effect
)

// convPartition: the partition length P is the next power of two at or above a quarter of the impulse response, between 64 and
// 32768 frames. The transform size is 2P.
func convPartition(m int) int {
	p := convMinPart
	for p < convMaxPart && 4*p < m {
		p <<= 1
	}
	return p
}

// convChannel: wet[t] = sum_k x[k] h[t-k] for t < total, by uniformly partitioned overlap-add. The impulse response is cut into
// ceil(m/P) partitions of P frames whose spectra are computed once; every input block of P frames is transformed once, kept in a
// ring of spectra (a frequency-domain delay line), and the output block j is the inverse transform of the sum over partitions
// k of (spectrum of input block j-k) * (spectrum of partition k).
func convChannel(x, h []float64, total int) []float64 {
	n, m := len(x), len(h)
	P := convPartition(m)
	N := 2 * P
	plan := newFFTPlan(N)
	np := (m + P - 1) / P
	H := make([][]complex128, np)
	for k := 0; k < np; k++ {
		b := make([]complex128, N)
		for i := 0; i < P && k*P+i < m; i++ {
			b[i] = complex(h[k*P+i], 0)
		}
		plan.forward(b)
		H[k] = b
	}
	nb := (n + P - 1) / P
	jmax := (total + P - 1) / P
	if jmax > nb+np-1 {
		jmax = nb + np - 1 // later blocks are exactly zero
	}
	if jmax < 0 {
		jmax = 0
	}
	fdl := make([][]complex128, np)
	for k := range fdl {
		fdl[k] = make([]complex128, N) // zero spectra: there is no input before the first block
	}
	size := (jmax + 2) * P
	if size < total {
		size = total
	}
	wet := make([]float64, size)
	acc := make([]complex128, N)
	for j := 0; j < jmax; j++ {
		cur := fdl[j%np]
		for i := range cur {
			cur[i] = 0
		}
		if j < nb {
			for i := 0; i < P && j*P+i < n; i++ {
				cur[i] = complex(x[j*P+i], 0)
			}
			plan.forward(cur)
		}
		for i := range acc {
			acc[i] = 0
		}
		for k := 0; k < np && k <= j; k++ {
			sp := fdl[(j-k)%np]
			hk := H[k]
			for i := 0; i < N; i++ {
				acc[i] += sp[i] * hk[i]
			}
		}
		plan.inverse(acc)
		base := j * P
		for i := 0; i < N; i++ {
			wet[base+i] += real(acc[i])
		}
	}
	return wet[:total]
}

// fxConvolve: out = (1-mix) * dry + mix * (x * ir), `tail` frames longer than the input. The impulse response has the same
// rate as the signal and is not normalised; channel c of the signal meets channel c of the response.
func fxConvolve(x, ir []float64, rate int, mix float64, tailMs float64) []float64 {
	n := len(x) / 2
	total := n + fxFrames(tailMs, rate)
	out := make([]float64, total*2)
	for c := 0; c < 2; c++ {
		xs := make([]float64, n)
		for i := range xs {
			xs[i] = x[2*i+c]
		}
		hs := make([]float64, len(ir)/2)
		for i := range hs {
			hs[i] = ir[2*i+c]
		}
		wet := convChannel(xs, hs, total)
		for t := 0; t < total; t++ {
			dry := 0.0
			if t < n {
				dry = xs[t]
			}
			out[2*t+c] = (1-mix)*dry + mix*wet[t]
		}
	}
	return out
}

// ---------------------------------------------------------------- modulated delay: chorus and flanger

// fxLagrange4 returns the weights of the cubic Lagrange interpolator for the nodes -1, 0, 1, 2 at fractional position mu in [0, 1).
func fxLagrange4(mu float64) (w0, w1, w2, w3 float64) {
	w0 = -mu * (mu - 1) * (mu - 2) / 6
	w1 = (mu + 1) * (mu - 1) * (mu - 2) / 2
	w2 = -(mu + 1) * mu * (mu - 2) / 2
	w3 = (mu + 1) * mu * (mu - 1) / 6
	return
}

// fxModDelay: d[t] = x[t] + fb * w[t], w[t] = d(t - D(t)) read with cubic Lagrange interpolation, out = (1-mix)*x + mix*w.
// D(t) = base + depth * sin(2 pi f t / rate + phase), in frames; the right channel's phase is `spread` degrees ahead of the left.
// The output is `tail` frames longer than the input so the feedback can ring out.
func fxModDelay(x []float64, rate int, baseMs, depthMs, lfoHz, spreadDeg, fb, mix, tailMs float64) []float64 {
	n := len(x) / 2
	total := n + fxFrames(tailMs, rate)
	out := make([]float64, total*2)
	fr := float64(rate)
	for c := 0; c < 2; c++ {
		ph := 0.0
		if c == 1 {
			ph = spreadDeg * math.Pi / 180
		}
		d := make([]float64, total)
		w := make([]float64, total)
		for t := 0; t < total; t++ {
			D := (baseMs + depthMs*math.Sin(2*math.Pi*lfoHz*float64(t)/fr+ph)) * fr / 1000
			p := float64(t) - D
			i0 := int(math.Floor(p))
			mu := p - float64(i0)
			w0, w1, w2, w3 := fxLagrange4(mu)
			s := 0.0
			if i := i0 - 1; i >= 0 {
				s += w0 * d[i]
			}
			if i := i0; i >= 0 {
				s += w1 * d[i]
			}
			if i := i0 + 1; i >= 0 {
				s += w2 * d[i]
			}
			if i := i0 + 2; i >= 0 {
				s += w3 * d[i]
			}
			w[t] = s
			in := 0.0
			if t < n {
				in = x[2*t+c]
			}
			d[t] = in + fb*s
			out[2*t+c] = (1-mix)*in + mix*s
		}
	}
	return out
}

func space2Builtin(s string, a []Val) Val {
	switch s {
	case "audio_gate2":
		// (samples, rate, threshold_db, attack_ms, hold_ms, release_ms, range_db, sidechain, lookahead_ms, highpass_hz, lowpass_hz)
		rate := a[1].int()
		x := studioStereo(a[0], rate)
		th, at, hold, rl, rg := a[2].num(), a[3].num(), a[4].num(), a[5].num(), a[6].num()
		look, hp, lp := a[8].num(), a[9].num(), a[10].num()
		if math.IsNaN(th+at+hold+rl+rg+look+hp+lp) || th > 0 || th < -120 || at < 0.01 || at > 5000 || hold < 0 || hold > 5000 ||
			rl < 0.01 || rl > 5000 || rg > 0 || rg < -120 {
			fail("invalid gate")
		}
		nyq := 0.45 * float64(rate)
		if look < 0 || look > 200 || hp < 0 || (hp > 0 && (hp < 5 || hp > nyq)) || lp < 0 || (lp > 0 && (lp < 20 || lp > nyq)) ||
			(hp > 0 && lp > 0 && hp >= lp) {
			fail("invalid gate sidechain")
		}
		sc := x
		if len(a[7].arr()) != 0 {
			sc = studioStereo(a[7], rate)
			if len(sc) != len(x) {
				fail("sidechain length differs")
			}
		}
		return Val{A: fxGate2(x, sc, rate, th, at, hold, rl, rg, look, hp, lp), K: 1}
	case "audio_convolve":
		// (samples, impulse_response, rate, mix, tail_ms)
		rate := a[2].int()
		x := studioStereo(a[0], rate)
		ir := studioStereo(a[1], rate)
		mix, tail := a[3].num(), a[4].num()
		if len(ir) == 0 {
			fail("empty impulse response")
		}
		if len(ir)/2 > convMaxIR {
			fail("impulse response too long")
		}
		if math.IsNaN(mix+tail) || mix < 0 || mix > 1 || tail < 0 || tail > 60000 {
			fail("invalid convolution")
		}
		if len(x)/2+fxFrames(tail, rate) > convMaxTotal {
			fail("convolution output too long")
		}
		return Val{A: fxConvolve(x, ir, rate, mix, tail), K: 1}
	case "audio_modfx":
		// (samples, rate, base_ms, depth_ms, lfo_hz, spread_deg, feedback, mix, tail_ms)
		rate := a[1].int()
		x := studioStereo(a[0], rate)
		base, depth, lfo, spread, fb, mix, tail := a[2].num(), a[3].num(), a[4].num(), a[5].num(), a[6].num(), a[7].num(), a[8].num()
		if math.IsNaN(base+depth+lfo+spread+fb+mix+tail) || math.IsInf(base+depth+lfo+spread+fb+mix+tail, 0) ||
			base > 100 || depth < 0 || depth > base || (base-depth)*float64(rate)/1000 < 3 ||
			lfo < 0 || lfo > 20 || spread < -360 || spread > 360 || fb < -0.98 || fb > 0.98 || mix < 0 || mix > 1 ||
			tail < 0 || tail > 30000 {
			fail("invalid modulated delay")
		}
		if len(x)/2+fxFrames(tail, rate) > convMaxTotal {
			fail("modulated delay output too long")
		}
		return Val{A: fxModDelay(x, rate, base, depth, lfo, spread, fb, mix, tail), K: 1}
	}
	return analysisBuiltin(s, a)
}
