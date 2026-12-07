package main

import "math"

// Time-based and dynamics effects: delay, reverb, gate. Samples are
// stereo-interleaved float64, like every other audio kernel.

func fxFrames(ms float64, rate int) int {
	return int(math.Round(ms * float64(rate) / 1000))
}

// fxDelay: a stereo feedback delay with one-pole damping in the loop.
// d[t] = x[t] + fb * lp(d[t-D]);  wet[t] = d[t-D];  out = (1-mix)*x + mix*wet.
// The output is `tail` frames longer than the input so the echoes can ring out.
func fxDelay(x []float64, rate int, lms, rms, fb, damp, mix float64, tailMs float64) []float64 {
	n := len(x) / 2
	tail := fxFrames(tailMs, rate)
	total := n + tail
	out := make([]float64, total*2)
	for c := 0; c < 2; c++ {
		ms := lms
		if c == 1 {
			ms = rms
		}
		D := fxFrames(ms, rate)
		d := make([]float64, total)
		var lp float64
		coef := 0.0
		if damp > 0 {
			coef = math.Exp(-2 * math.Pi * damp / float64(rate))
		}
		for t := 0; t < total; t++ {
			in := 0.0
			if t < n {
				in = x[t*2+c]
			}
			fbv := 0.0
			if t >= D {
				v := d[t-D]
				if damp > 0 {
					lp = (1-coef)*v + coef*lp
					fbv = lp
				} else {
					fbv = v
				}
			}
			d[t] = in + fb*fbv
			wet := 0.0
			if t >= D {
				wet = d[t-D]
			}
			dry := 0.0
			if t < n {
				dry = x[t*2+c]
			}
			out[t*2+c] = (1-mix)*dry + mix*wet
		}
	}
	return out
}

// Freeverb tunings (Jezar, public domain) at 44100 Hz; scaled to the rate.
var fxCombs = []int{1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617}
var fxAllpass = []int{556, 441, 341, 225}

const fxSpread = 23

// fxReverb: Schroeder/Moorer style algorithmic reverb (8 damped feedback
// combs in parallel, 4 allpass filters in series, per channel, right channel
// offset by 23 samples). room 0..1, damp 0..1, width 0..1, mix 0..1.
func fxReverb(x []float64, rate int, room, damp, width, mix, tailMs float64) []float64 {
	n := len(x) / 2
	tail := fxFrames(tailMs, rate)
	total := n + tail
	scale := float64(rate) / 44100
	fb := room*0.28 + 0.7
	type comb struct {
		buf []float64
		i   int
		fs  float64
	}
	type ap struct {
		buf []float64
		i   int
	}
	mk := func(extra int) ([]comb, []ap) {
		cs := make([]comb, len(fxCombs))
		for k, l := range fxCombs {
			cs[k] = comb{buf: make([]float64, int(math.Round(float64(l+extra)*scale)))}
		}
		as := make([]ap, len(fxAllpass))
		for k, l := range fxAllpass {
			as[k] = ap{buf: make([]float64, int(math.Round(float64(l+extra)*scale)))}
		}
		return cs, as
	}
	cl, al := mk(0)
	cr, ar := mk(fxSpread)
	wl := make([]float64, total)
	wr := make([]float64, total)
	run := func(cs []comb, as []ap, in float64) float64 {
		var sum float64
		for k := range cs {
			c := &cs[k]
			o := c.buf[c.i]
			c.fs = o*(1-damp) + c.fs*damp
			c.buf[c.i] = in + c.fs*fb
			c.i++
			if c.i == len(c.buf) {
				c.i = 0
			}
			sum += o
		}
		for k := range as {
			a := &as[k]
			bo := a.buf[a.i]
			a.buf[a.i] = sum + bo*0.5
			sum = bo - sum
			a.i++
			if a.i == len(a.buf) {
				a.i = 0
			}
		}
		return sum
	}
	for t := 0; t < total; t++ {
		in := 0.0
		if t < n {
			in = (x[t*2] + x[t*2+1]) * 0.015
		}
		wl[t] = run(cl, al, in)
		wr[t] = run(cr, ar, in)
	}
	w1 := width/2 + 0.5
	w2 := (1 - width) / 2
	out := make([]float64, total*2)
	for t := 0; t < total; t++ {
		dl, dr := 0.0, 0.0
		if t < n {
			dl, dr = x[t*2], x[t*2+1]
		}
		l := wl[t]*w1 + wr[t]*w2
		r := wr[t]*w1 + wl[t]*w2
		out[t*2] = (1-mix)*dl + mix*3*l
		out[t*2+1] = (1-mix)*dr + mix*3*r
	}
	return out
}

// fxGate: a downward gate with hold. Level is the larger absolute channel
// value (stereo-linked). The gate is open while the level has been at or above
// the threshold within the last `hold` milliseconds; the gain moves toward 1
// (open) or toward `range` (closed) with one-pole attack and release.
func fxGate(x, sc []float64, rate int, th, at, hold, rl, rangeDb float64) []float64 {
	ca := math.Exp(-1 / (float64(rate) * at / 1000))
	cr := math.Exp(-1 / (float64(rate) * rl / 1000))
	H := fxFrames(hold, rate)
	closed := dbToLin(rangeDb)
	out := make([]float64, len(x))
	thl := dbToLin(th)
	gain := closed
	since := H + 1
	for i := 0; i < len(x); i += 2 {
		lvl := math.Max(math.Abs(sc[i]), math.Abs(sc[i+1]))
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
		out[i], out[i+1] = x[i]*gain, x[i+1]*gain
	}
	return out
}

func fxBuiltin(s string, a []Val) Val {
	switch s {
	case "audio_delay":
		// (samples, rate, left_ms, right_ms, feedback, damp_hz, mix, tail_ms)
		rate := a[1].int()
		x := studioStereo(a[0], rate)
		lms, rms, fb, damp, mix, tail := a[2].num(), a[3].num(), a[4].num(), a[5].num(), a[6].num(), a[7].num()
		if math.IsNaN(lms+rms+fb+damp+mix+tail) || lms < 1 || rms < 1 || lms > 5000 || rms > 5000 ||
			fb < 0 || fb > 0.98 || damp < 0 || damp > float64(rate)/2 || mix < 0 || mix > 1 || tail < 0 || tail > 30000 {
			fail("invalid delay")
		}
		if len(x)/2+fxFrames(tail, rate) > 20000000 {
			fail("delay output too long")
		}
		return Val{A: fxDelay(x, rate, lms, rms, fb, damp, mix, tail), K: 1}
	case "audio_reverb":
		// (samples, rate, room, damp, width, mix, tail_ms)
		rate := a[1].int()
		x := studioStereo(a[0], rate)
		room, damp, width, mix, tail := a[2].num(), a[3].num(), a[4].num(), a[5].num(), a[6].num()
		if math.IsNaN(room+damp+width+mix+tail) || room < 0 || room > 1 || damp < 0 || damp >= 1 ||
			width < 0 || width > 1 || mix < 0 || mix > 1 || tail < 0 || tail > 60000 {
			fail("invalid reverb")
		}
		if len(x)/2+fxFrames(tail, rate) > 20000000 {
			fail("reverb output too long")
		}
		return Val{A: fxReverb(x, rate, room, damp, width, mix, tail), K: 1}
	case "audio_gate":
		// (samples, rate, threshold_db, attack_ms, hold_ms, release_ms, range_db, sidechain)
		rate := a[1].int()
		x := studioStereo(a[0], rate)
		th, at, hold, rl, rg := a[2].num(), a[3].num(), a[4].num(), a[5].num(), a[6].num()
		if math.IsNaN(th+at+hold+rl+rg) || th > 0 || th < -120 || at < 0.01 || at > 5000 || hold < 0 || hold > 5000 ||
			rl < 0.01 || rl > 5000 || rg > 0 || rg < -120 {
			fail("invalid gate")
		}
		sc := x
		if len(a[7].arr()) != 0 {
			sc = studioStereo(a[7], rate)
			if len(sc) != len(x) {
				fail("sidechain length differs")
			}
		}
		return Val{A: fxGate(x, sc, rate, th, at, hold, rl, rg), K: 1}
	}
	return analysisBuiltin(s, a)
}
