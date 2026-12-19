package main

import "math"

// Instrument voices (physical or additive models) and a mixer. Everything is
// deterministic: the same arguments give the same samples.

const (
	voiceSine  = 0
	voicePluck = 1
	voicePad   = 2
	voiceBell  = 3
	voiceBass  = 4
	voicePiano = 5
)

// releaseOf is the tail, in seconds, a voice needs after the note ends.
func releaseOf(kind int) float64 {
	switch kind {
	case voiceSine:
		return 0.04
	case voicePluck:
		return 0.25
	case voicePad:
		return 0.35
	case voiceBell:
		return 2.5
	case voiceBass:
		return 0.12
	}
	return 0.35
}

func lcg(seed *uint32) float64 {
	*seed = *seed*1664525 + 1013904223
	return float64(*seed>>8)/float64(1<<23) - 1
}

// noteEnv: linear attack, then 1 until `dur`, then an exponential-ish release over `rel`.
func noteEnv(t, dur, att, rel float64) float64 {
	e := 1.0
	if att > 0 && t < att {
		e = t / att
	}
	if t > dur {
		x := (t - dur) / rel
		if x >= 1 {
			return 0
		}
		e *= (1 - x) * (1 - x)
	}
	return e
}

func voiceSamples(kind int, f, dur, amp float64, rate int) []float64 {
	fr := float64(rate)
	rel := releaseOf(kind)
	n := int(math.Ceil((dur + rel) * fr))
	m := make([]float64, n)
	switch kind {
	case voiceSine:
		for i := range m {
			t := float64(i) / fr
			m[i] = math.Sin(2*math.Pi*f*t) * noteEnv(t, dur, 0.005, rel)
		}
	case voiceBass:
		for i := range m {
			t := float64(i) / fr
			ph := 2 * math.Pi * f * t
			v := math.Sin(ph) + 0.5*math.Sin(2*ph) + 0.25*math.Sin(3*ph)
			dec := 0.7 + 0.3*math.Exp(-t*6)
			m[i] = math.Tanh(1.2*v) / math.Tanh(1.2) * dec * noteEnv(t, dur, 0.008, rel) * 0.7
		}
	case voicePad:
		for i := range m {
			t := float64(i) / fr
			var v float64
			for h := 1; h <= 6; h++ {
				if f*float64(h) >= fr/2 {
					break
				}
				w := 1 / float64(h)
				v += w * (math.Sin(2*math.Pi*f*float64(h)*1.0017*t) + math.Sin(2*math.Pi*f*float64(h)*0.9983*t)) / 2
			}
			m[i] = v * noteEnv(t, dur, 0.08, rel) / 2.2
		}
	case voiceBell:
		ratios := []float64{1, 2.76, 5.40, 8.93, 13.34}
		amps := []float64{1, 0.6, 0.45, 0.3, 0.18}
		decs := []float64{1.2, 1.8, 2.6, 3.6, 5}
		for i := range m {
			t := float64(i) / fr
			var v float64
			for k := range ratios {
				if f*ratios[k] >= fr/2 {
					continue
				}
				v += amps[k] * math.Sin(2*math.Pi*f*ratios[k]*t) * math.Exp(-t*decs[k])
			}
			e := math.Min(1, t/0.002)
			if end := dur + rel; t > end-0.3 {
				e *= math.Max(0, (end - t) / 0.3)
			}
			m[i] = v * e / 2.2
		}
	case voicePiano:
		// stiff string: partial n at n f sqrt(1 + B n^2), hammer near 1/8 of the string, two-stage decay
		B := 0.00008 * math.Pow(f/261.63, 2)
		type partial struct{ fr, a, d float64 }
		var ps []partial
		for h := 1; h <= 24; h++ {
			pf := f * float64(h) * math.Sqrt(1+B*float64(h*h))
			if pf >= fr/2 {
				break
			}
			a := math.Abs(math.Sin(math.Pi*float64(h)/8)) / math.Pow(float64(h), 1.05)
			ps = append(ps, partial{pf, a, 0.6 + 0.35*float64(h*h)/4 + 1.5/(1+f/200)})
		}
		var norm float64
		for _, p := range ps {
			norm += p.a
		}
		for i := range m {
			t := float64(i) / fr
			var v float64
			for _, p := range ps {
				v += p.a * math.Sin(2*math.Pi*p.fr*t) * (0.6*math.Exp(-t*p.d) + 0.4*math.Exp(-t*p.d*0.25))
			}
			m[i] = v / norm * 1.8 * math.Min(1, t/0.002) * noteEnv(t, dur, 0, rel)
		}
	case voicePluck:
		// Karplus-Strong: a delay line fed back through a two-point average (half a sample of delay)
		// and a loss; the fractional part of the delay is a cubic Lagrange interpolator.
		D := fr/f - 0.5
		N := int(math.Floor(D))
		if N < 4 {
			return m
		}
		frac := D - float64(N)
		u := 1 - frac
		wm1 := -u * (u - 1) * (u - 2) / 6
		w0 := (u + 1) * (u - 1) * (u - 2) / 2
		w1 := -(u + 1) * u * (u - 2) / 2
		w2 := (u + 1) * u * (u - 1) / 6
		total := len(m) + N + 8
		buf := make([]float64, total)
		seed := uint32(f*1000) + 7
		start := N + 3
		for i := 0; i < start; i++ {
			buf[i] = lcg(&seed)
		}
		for i := 1; i < start; i++ { // soften the pluck
			buf[i] = 0.6*buf[i] + 0.4*buf[i-1]
		}
		vprev := 0.0
		for n := start; n < total; n++ {
			v := wm1*buf[n-N-2] + w0*buf[n-N-1] + w1*buf[n-N] + w2*buf[n-N+1]
			buf[n] = 0.9968 * 0.5 * (v + vprev)
			vprev = v
		}
		peak := 0.0
		for i := range m {
			m[i] = buf[start+i]
			peak = math.Max(peak, math.Abs(m[i]))
		}
		if peak > 0 {
			for i := range m {
				t := float64(i) / fr
				m[i] = m[i] / peak * noteEnv(t, dur, 0.001, rel)
			}
		}
	}
	// every voice is scaled so that its loudest sample is exactly `amp`
	peakAll := 0.0
	for _, v := range m {
		peakAll = math.Max(peakAll, math.Abs(v))
	}
	if peakAll > 0 {
		for i := range m {
			m[i] /= peakAll
		}
	}
	out := make([]float64, len(m)*2)
	for i, v := range m {
		out[i*2], out[i*2+1] = v*amp, v*amp
	}
	return out
}

func voiceBuiltin(s string, a []Val) Val {
	switch s {
	case "audio_voice":
		// (kind, freq, dur, amp, rate) -> stereo samples, duration plus the voice's release tail
		kind, f, dur, amp, rate := a[0].int(), a[1].num(), a[2].num(), a[3].num(), a[4].int()
		if kind < 0 || kind > 5 || !(f >= 16 && f <= 8000) || !(dur > 0 && dur <= 60) || !(amp >= 0 && amp <= 4) || rate < 8000 || rate > 192000 {
			fail("invalid voice")
		}
		return Val{A: voiceSamples(kind, f, dur, amp, rate), K: 1}
	case "audio_bus":
		return stereoBus(a[0].int(), *a[1].list(), *a[2].list())
	case "audio_mix":
		// (dst, src, offset_frames, gain_left, gain_right): returns dst + src placed at the offset
		dst, src := a[0].arr(), a[1].arr()
		off, gl, gr := a[2].int(), a[3].num(), a[4].num()
		if len(dst)%2 != 0 || len(src)%2 != 0 || off < 0 || math.IsNaN(gl+gr) || math.Abs(gl) > 16 || math.Abs(gr) > 16 {
			fail("invalid mix")
		}
		out := make([]float64, len(dst))
		copy(out, dst)
		n := len(src) / 2
		for i := 0; i < n; i++ {
			j := (off + i) * 2
			if j+1 >= len(out) {
				break
			}
			out[j] += src[i*2] * gl
			out[j+1] += src[i*2+1] * gr
		}
		return Val{A: out, K: 1}
	}
	return vectorBuiltin(s, a)
}
