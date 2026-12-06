package main

import (
	"encoding/binary"
	"math"
	"os"
)

// Audio kernels. Samples are stereo-interleaved float64 in -1..1 (L, R, L, R...),
// the same layout the host `wav` builtin writes.

func studioStereo(v Val, rate int) []float64 {
	x := v.arr()
	if rate < 8000 || rate > 192000 || len(x)%2 != 0 {
		fail("invalid stereo audio")
	}
	for _, s := range x {
		if math.IsNaN(s) || math.IsInf(s, 0) {
			fail("nonfinite audio")
		}
	}
	return x
}

func dbToLin(db float64) float64 { return math.Pow(10, db/20) }

func studioAudio(s string, a []Val) Val {
	switch s {
	case "wav_read":
		data, e := os.ReadFile(a[0].str())
		if e != nil {
			fail("%v", e)
		}
		if len(data) < 44 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
			fail("wav_read: not a WAV file")
		}
		var rate, ch, bits, format int
		var pcm []byte
		for p := 12; p+8 <= len(data); {
			id := string(data[p : p+4])
			n := int(binary.LittleEndian.Uint32(data[p+4 : p+8]))
			if n < 0 || p+8+n > len(data) {
				n = len(data) - p - 8
			}
			body := data[p+8 : p+8+n]
			if id == "fmt " && n >= 16 {
				format = int(binary.LittleEndian.Uint16(body[0:2]))
				ch = int(binary.LittleEndian.Uint16(body[2:4]))
				rate = int(binary.LittleEndian.Uint32(body[4:8]))
				bits = int(binary.LittleEndian.Uint16(body[14:16]))
			}
			if id == "data" {
				pcm = body
			}
			p += 8 + n + n%2
		}
		if rate < 8000 || rate > 192000 || (ch != 1 && ch != 2) || pcm == nil {
			fail("wav_read: unsupported file")
		}
		var vals []float64
		switch {
		case format == 1 && bits == 16:
			for i := 0; i+2 <= len(pcm); i += 2 {
				vals = append(vals, float64(int16(binary.LittleEndian.Uint16(pcm[i:])))/32768)
			}
		case format == 1 && bits == 24:
			for i := 0; i+3 <= len(pcm); i += 3 {
				v := int32(pcm[i]) | int32(pcm[i+1])<<8 | int32(int8(pcm[i+2]))<<16
				vals = append(vals, float64(v)/8388608)
			}
		case format == 3 && bits == 32:
			for i := 0; i+4 <= len(pcm); i += 4 {
				vals = append(vals, float64(math.Float32frombits(binary.LittleEndian.Uint32(pcm[i:]))))
			}
		default:
			fail("wav_read: only 16/24-bit PCM and 32-bit float are supported")
		}
		out := vals
		if ch == 1 {
			out = make([]float64, 0, 2*len(vals))
			for _, v := range vals {
				out = append(out, v, v)
			}
		} else if len(out)%2 != 0 {
			out = out[:len(out)-1]
		}
		l := listval()
		*l.list() = append(*l.list(), number(float64(rate)), Val{A: out, K: 1})
		return l
	case "audio_biquad":
		rate := a[1].int()
		x := studioStereo(a[0], rate)
		kind := a[2].int()
		f, q, g := a[3].num(), a[4].num(), a[5].num()
		if kind < 0 || kind > 4 || !(f > 0 && f < float64(rate)/2) || !(q > 0.01 && q <= 100) || math.IsNaN(g) || math.Abs(g) > 60 {
			fail("invalid filter")
		}
		b0, b1, b2, a1, a2 := biquadCoefs(kind, float64(rate), f, q, g)
		out := make([]float64, len(x))
		for c := 0; c < 2; c++ {
			var x1, x2, y1, y2 float64
			for i := c; i < len(x); i += 2 {
				y := b0*x[i] + b1*x1 + b2*x2 - a1*y1 - a2*y2
				x2, x1, y2, y1 = x1, x[i], y1, y
				out[i] = y
			}
		}
		return Val{A: out, K: 1}
	case "audio_compress":
		// (samples, rate, threshold_db, ratio, attack_ms, release_ms, makeup_db, sidechain)
		rate := a[1].int()
		x := studioStereo(a[0], rate)
		th, ratio, at, rl, mk := a[2].num(), a[3].num(), a[4].num(), a[5].num(), a[6].num()
		if math.IsNaN(th+ratio+at+rl+mk) || ratio < 1 || ratio > 1000 || at < 0.01 || at > 5000 || rl < 0.01 || rl > 5000 || th > 0 || th < -120 || math.Abs(mk) > 60 {
			fail("invalid compressor")
		}
		sc := x
		if len(a[7].arr()) != 0 {
			sc = studioStereo(a[7], rate)
			if len(sc) != len(x) {
				fail("sidechain length differs")
			}
		}
		ca := math.Exp(-1 / (float64(rate) * at / 1000))
		cr := math.Exp(-1 / (float64(rate) * rl / 1000))
		out := make([]float64, len(x))
		var gr float64
		for i := 0; i < len(x); i += 2 {
			lvl := math.Max(math.Abs(sc[i]), math.Abs(sc[i+1]))
			ldb := -200.0
			if lvl > 1e-10 {
				ldb = 20 * math.Log10(lvl)
			}
			over := ldb - th
			target := 0.0
			if over > 0 {
				target = over * (1 - 1/ratio)
			}
			if target > gr {
				gr = ca*gr + (1-ca)*target
			} else {
				gr = cr*gr + (1-cr)*target
			}
			gain := dbToLin(mk - gr)
			out[i], out[i+1] = x[i]*gain, x[i+1]*gain
		}
		return Val{A: out, K: 1}
	case "audio_limit":
		// (samples, rate, ceiling_db, lookahead_ms): inter-sample peaks are
		// estimated at 8x with a windowed-sinc (Lanczos, 64 taps); a lookahead
		// minimum filter plus a moving average keeps the gain below the limit at
		// every sample. The output is measured the same way and, if it still
		// exceeds the ceiling, limited again (at most three extra passes).
		rate := a[1].int()
		x := studioStereo(a[0], rate)
		cdb, la := a[2].num(), a[3].num()
		if math.IsNaN(cdb+la) || cdb > 0 || cdb < -60 || la < 0.1 || la > 50 {
			fail("invalid limiter")
		}
		ceil := dbToLin(cdb)
		L := int(math.Ceil(la * float64(rate) / 1000))
		out := limitPass(x, ceil, L)
		for pass := 0; pass < 3; pass++ {
			pk := overPeak(out)
			if pk <= ceil*1.0005 {
				break
			}
			out = limitPass(out, ceil*ceil/pk, L)
		}
		return Val{A: out, K: 1}
	case "audio_lufs":
		rate := a[1].int()
		x := studioStereo(a[0], rate)
		return number(integratedLUFS(x, float64(rate)))
	}
	fail("unknown studio builtin %s", s)
	return Val{}
}

// lanczosAt interpolates the signal at i + t (0 < t < 1) with a Lanczos-32 window.
func lanczosAt(x []float64, n, i, c int, t float64) float64 {
	const a = 32
	sinc := func(v float64) float64 {
		if v == 0 {
			return 1
		}
		return math.Sin(math.Pi*v) / (math.Pi * v)
	}
	var acc float64
	for k := -a + 1; k <= a; k++ {
		j := i + k
		if j < 0 {
			j = 0
		}
		if j > n-1 {
			j = n - 1
		}
		d := t - float64(k)
		acc += x[j*2+c] * sinc(d) * sinc(d/a)
	}
	return acc
}

// RBJ audio-EQ-cookbook coefficients, normalised so a0 = 1.
// kinds: 0 low-pass, 1 high-pass, 2 peaking, 3 low shelf, 4 high shelf.
func biquadCoefs(kind int, fs, f0, q, gdb float64) (b0, b1, b2, a1, a2 float64) {
	w := 2 * math.Pi * f0 / fs
	cw, sw := math.Cos(w), math.Sin(w)
	al := sw / (2 * q)
	A := math.Pow(10, gdb/40)
	var a0 float64
	switch kind {
	case 0:
		b0, b1, b2 = (1-cw)/2, 1-cw, (1-cw)/2
		a0, a1, a2 = 1+al, -2*cw, 1-al
	case 1:
		b0, b1, b2 = (1+cw)/2, -(1 + cw), (1+cw)/2
		a0, a1, a2 = 1+al, -2*cw, 1-al
	case 2:
		b0, b1, b2 = 1+al*A, -2*cw, 1-al*A
		a0, a1, a2 = 1+al/A, -2*cw, 1-al/A
	case 3:
		sq := 2 * math.Sqrt(A) * al
		b0 = A * ((A + 1) - (A-1)*cw + sq)
		b1 = 2 * A * ((A - 1) - (A+1)*cw)
		b2 = A * ((A + 1) - (A-1)*cw - sq)
		a0 = (A + 1) + (A-1)*cw + sq
		a1 = -2 * ((A - 1) + (A+1)*cw)
		a2 = (A + 1) + (A-1)*cw - sq
	case 4:
		sq := 2 * math.Sqrt(A) * al
		b0 = A * ((A + 1) + (A-1)*cw + sq)
		b1 = -2 * A * ((A - 1) + (A+1)*cw)
		b2 = A * ((A + 1) + (A-1)*cw - sq)
		a0 = (A + 1) - (A-1)*cw + sq
		a1 = 2 * ((A - 1) - (A+1)*cw)
		a2 = (A + 1) - (A-1)*cw - sq
	}
	return b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0
}

// ITU-R BS.1770-4 / EBU R128 integrated loudness with the two gates.
func integratedLUFS(x []float64, fs float64) float64 {
	n := len(x) / 2
	// K-weighting: high shelf then RLB high-pass (coefficients as in the standard,
	// re-derived for any sample rate).
	f0, G, Q := 1681.974450955533, 3.999843853973347, 0.7071752369554196
	K := math.Tan(math.Pi * f0 / fs)
	Vh := math.Pow(10, G/20)
	Vb := math.Pow(Vh, 0.4996667741545416)
	a0 := 1 + K/Q + K*K
	sb0, sb1, sb2 := (Vh+Vb*K/Q+K*K)/a0, 2*(K*K-Vh)/a0, (Vh-Vb*K/Q+K*K)/a0
	sa1, sa2 := 2*(K*K-1)/a0, (1-K/Q+K*K)/a0
	f1, Q1 := 38.13547087602444, 0.5003270373238773
	K1 := math.Tan(math.Pi * f1 / fs)
	r0 := 1 + K1/Q1 + K1*K1
	ra1, ra2 := 2*(K1*K1-1)/r0, (1-K1/Q1+K1*K1)/r0
	z := make([]float64, n*2)
	for c := 0; c < 2; c++ {
		var x1, x2, y1, y2, u1, u2, v1, v2 float64
		for i := 0; i < n; i++ {
			xi := x[i*2+c]
			y := sb0*xi + sb1*x1 + sb2*x2 - sa1*y1 - sa2*y2
			x2, x1, y2, y1 = x1, xi, y1, y
			v := y - 2*u1 + u2 - ra1*v1 - ra2*v2 // RLB: b = [1, -2, 1] on y
			u2, u1, v2, v1 = u1, y, v1, v
			z[i*2+c] = v
		}
	}
	blk := int(math.Round(0.4 * fs))
	step := int(math.Round(0.1 * fs))
	if n < blk {
		return -200
	}
	var energies []float64
	for s := 0; s+blk <= n; s += step {
		var sum float64
		for c := 0; c < 2; c++ {
			var e float64
			for i := s; i < s+blk; i++ {
				e += z[i*2+c] * z[i*2+c]
			}
			sum += e / float64(blk)
		}
		energies = append(energies, sum)
	}
	lk := func(e float64) float64 { return -0.691 + 10*math.Log10(e) }
	var absSum float64
	var absN int
	for _, e := range energies {
		if e > 0 && lk(e) > -70 {
			absSum += e
			absN++
		}
	}
	if absN == 0 {
		return -200
	}
	rel := lk(absSum/float64(absN)) - 10
	var sum float64
	var cnt int
	for _, e := range energies {
		if e > 0 && lk(e) > -70 && lk(e) > rel {
			sum += e
			cnt++
		}
	}
	if cnt == 0 {
		return -200
	}
	return lk(sum / float64(cnt))
}

// overPeak is the largest |sample| or 8x Lanczos inter-sample value.
func overPeak(x []float64) float64 {
	n := len(x) / 2
	pk := 0.0
	for i := 0; i < n; i++ {
		for c := 0; c < 2; c++ {
			pk = math.Max(pk, math.Abs(x[i*2+c]))
			if i+1 < n {
				for k := 1; k < 8; k++ {
					pk = math.Max(pk, math.Abs(lanczosAt(x, n, i, c, float64(k)/8)))
				}
			}
		}
	}
	return pk
}

// limitPass applies one lookahead-limiter pass.
func limitPass(x []float64, ceil float64, L int) []float64 {
	n := len(x) / 2
	tgt := make([]float64, n)
	for i := 0; i < n; i++ {
		pk := 0.0
		for c := 0; c < 2; c++ {
			pk = math.Max(pk, math.Abs(x[i*2+c]))
			if i+1 < n {
				for k := 1; k < 8; k++ {
					pk = math.Max(pk, math.Abs(lanczosAt(x, n, i, c, float64(k)/8)))
				}
			}
		}
		tgt[i] = 1
		if pk > ceil {
			tgt[i] = ceil / pk
		}
	}
	m := make([]float64, n)
	for i := 0; i < n; i++ {
		v := 1.0
		for k := max(0, i-L); k <= min(n-1, i+L); k++ {
			v = math.Min(v, tgt[k])
		}
		m[i] = v
	}
	out := make([]float64, len(x))
	for i := 0; i < n; i++ {
		var sum float64
		cnt := 0
		for k := max(0, i-L); k <= i; k++ {
			sum += m[k]
			cnt++
		}
		// before the start the envelope holds its first value, so the first
		// samples are limited exactly like the rest
		sum += float64(L+1-cnt) * m[0]
		g := sum / float64(L+1)
		out[i*2], out[i*2+1] = x[i*2]*g, x[i*2+1]*g
	}
	return out
}
