#!/usr/bin/env python3
"""Mutation testing of the SPACE 2 kernels and lib/space.nex, by hand-written mutants.

Each mutant is one deliberate fault of the kind a reviewer would try first (a flipped sign, a swapped comparison, a dropped term, an
off-by-one, a wrong constant, a missing case, a limit moved) applied to a copy of cmd/nex/studio_space2.go or lib/space.nex. The copy
is built and three stages run on it, cheapest first:

    1. tests/space2.nex                 the references written in NEX
    2. tests/space2_check.py --quick    numpy, scipy, exact integer sums, mirrors, refusals (smaller cases)
    3. tests/space2_check.py            the same checks at full size (only for what stages 1 and 2 let through)

A mutant is CAUGHT when any stage fails; one that passes all three SURVIVES, and a survivor means a check is missing, unless the mutant
is argued to be equivalent (the program computes the same thing). The equivalent ones are listed apart and are expected to survive.

    python3 tests/space2_mutate.py            run every mutant (sequentially: about 45 minutes)
    python3 tests/space2_mutate.py --list     only check that every mutation matches the source exactly once
    python3 tests/space2_mutate.py --equivalent   also run the mutants argued to be equivalent
    python3 tests/space2_mutate.py 3 17       run mutants 3 and 17

Not part of CI (it is slow); the result of the last run is recorded in docs/STUDIO.md.
"""
import os, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GO = shutil.which("go") or "go"
G = "cmd/nex/studio_space2.go"; L = "lib/space.nex"

M = [  # (file, old, new, what)
 # ---- gate: the sidechain filters
 (G, "fxButter2(det, c, 1, rate, hp)", "fxButter2(det, c, 0, rate, hp)", "gate2: the high-pass is a low-pass"),
 (G, "fxButter2(det, c, 0, rate, lp)", "fxButter2(det, c, 1, rate, lp)", "gate2: the low-pass is a high-pass"),
 (G, "biquadCoefs(kind, float64(rate), f, math.Sqrt2/2, 0)", "biquadCoefs(kind, float64(rate), f, 1, 0)", "gate2: filter Q of 1 instead of Butterworth"),
 (G, "for c := 0; c < 2; c++ {\n\t\t\tif hp > 0 {", "for c := 0; c < 1; c++ {\n\t\t\tif hp > 0 {", "gate2: only the left sidechain channel is filtered"),
 (G, "	if hp > 0 || lp > 0 {\n		det = make", "	if hp > 0 {\n		det = make", "gate2: a low-pass alone is ignored"),
 (G, "			if lp > 0 {\n				fxButter2", "			if lp > 0 && hp == 0 {\n				fxButter2", "gate2: the low-pass is skipped when a high-pass is set"),
 (G, "	for i := c; i < len(x); i += 2 {\n		y := b0*x[i] + b1*x1 + b2*x2 - a1*y1 - a2*y2", "	for i := c; i < len(x); i += 2 {\n		y := b0*x[i] + b1*x1 + b2*x2 + a1*y1 - a2*y2", "filter: sign of the first feedback term"),
 (G, "		x2, x1, y2, y1 = x1, x[i], y1, y\n", "		x2, x1, y2, y1 = x1, y, y1, y\n", "filter: the input history holds the output"),
 # ---- gate: lookahead and the state machine
 (G, "	L := fxFrames(look, rate)\n	closed", "	L := int(look * float64(rate) / 1000)\n	closed", "gate2: lookahead truncated instead of rounded"),
 (G, "	out := make([]float64, (n+L)*2)\n	gain := closed", "	out := make([]float64, n*2+2*L+2*L)\n	gain := closed", "gate2: the output is longer than it should be"),
 (G, "		if s := t - L; s >= 0 && s < n {", "		if s := t - L + 1; s >= 0 && s < n {", "gate2: the delay is one frame short"),
 (G, "		if s := t - L; s >= 0 && s < n {", "		if s := t; s >= 0 && s < n {", "gate2: the audio is not delayed"),
 (G, "		if t < n {\n			lvl = math.Max(math.Abs(det[2*t]), math.Abs(det[2*t+1]))", "		if t < n-1 {\n			lvl = math.Max(math.Abs(det[2*t]), math.Abs(det[2*t+1]))", "gate2: the last detector frame is dropped"),
 (G, "lvl = math.Max(math.Abs(det[2*t]), math.Abs(det[2*t+1]))", "lvl = math.Abs(det[2*t])", "gate2: the detector reads the left channel only"),
 (G, "lvl = math.Max(math.Abs(det[2*t]), math.Abs(det[2*t+1]))", "lvl = math.Abs(sc[2*t])", "gate2: the detector skips the filters"),
 (G, "		if lvl >= thl {\n			since = 0\n		} else {\n			since++\n		}\n		target := closed\n		if since <= H {\n			target = 1\n		}\n		if target > gain {\n			gain = ca*gain + (1-ca)*target\n		} else {\n			gain = cr*gain + (1-cr)*target\n		}\n		if s := t - L",
  "		if lvl > thl {\n			since = 0\n		} else {\n			since++\n		}\n		target := closed\n		if since <= H {\n			target = 1\n		}\n		if target > gain {\n			gain = ca*gain + (1-ca)*target\n		} else {\n			gain = cr*gain + (1-cr)*target\n		}\n		if s := t - L", "gate2: the threshold is open on equality"),
 (G, "		if since <= H {\n			target = 1\n		}\n		if target > gain {\n			gain = ca*gain + (1-ca)*target\n		} else {\n			gain = cr*gain + (1-cr)*target\n		}\n		if s := t - L", "		if since < H {\n			target = 1\n		}\n		if target > gain {\n			gain = ca*gain + (1-ca)*target\n		} else {\n			gain = cr*gain + (1-cr)*target\n		}\n		if s := t - L", "gate2: the hold is one frame short"),
 (G, "			gain = ca*gain + (1-ca)*target\n		} else {\n			gain = cr*gain + (1-cr)*target\n		}\n		if s := t - L", "			gain = cr*gain + (1-cr)*target\n		} else {\n			gain = ca*gain + (1-ca)*target\n		}\n		if s := t - L", "gate2: attack and release swapped"),
 (G, "	gain := closed\n	since := H + 1\n	for t := 0; t < n+L; t++ {", "	gain := 1.0\n	since := H + 1\n	for t := 0; t < n+L; t++ {", "gate2: the gate starts open"),
 (G, "	gain := closed\n	since := H + 1\n	for t := 0; t < n+L; t++ {", "	gain := closed\n	since := 0\n	for t := 0; t < n+L; t++ {", "gate2: the hold window is open at the start"),
 (G, "	ca := math.Exp(-1 / (float64(rate) * at / 1000))\n	cr := math.Exp(-1 / (float64(rate) * rl / 1000))\n	H := fxFrames(hold, rate)\n	L :=", "	ca := math.Exp(-1 / (float64(rate) * at / 100))\n	cr := math.Exp(-1 / (float64(rate) * rl / 1000))\n	H := fxFrames(hold, rate)\n	L :=", "gate2: attack time constant ten times short"),
 # ---- gate: validation
 (G, "look < 0 || look > 200", "look < 0 || look > 2000", "gate2: lookahead limit moved"),
 (G, "(hp < 5 || hp > nyq)", "(hp < 1 || hp > nyq)", "gate2: high-pass floor moved"),
 (G, "(lp < 20 || lp > nyq)", "(lp < 2 || lp > nyq)", "gate2: low-pass floor moved"),
 (G, "(lp < 20 || lp > nyq)", "(lp < 20 || lp > 2*nyq)", "gate2: low-pass ceiling moved"),
 (G, "(hp < 5 || hp > nyq)", "(hp < 5 || hp > 2*nyq)", "gate2: high-pass ceiling moved"),
 (G, "(hp > 0 && lp > 0 && hp >= lp)", "(hp > 0 && lp > 0 && hp > lp)", "gate2: a band of zero width is accepted"),
 (G, "			if len(sc) != len(x) {\n				fail(\"sidechain length differs\")\n			}\n		}\n		return Val{A: fxGate2", "			if len(sc) < len(x) {\n				fail(\"sidechain length differs\")\n			}\n		}\n		return Val{A: fxGate2", "gate2: a longer sidechain is accepted"),
 # ---- convolution: the FFT
 (G, "				a[i+k], a[i+k+h] = u+v, u-v", "				a[i+k], a[i+k+h] = u-v, u+v", "fft: the butterfly outputs are swapped"),
 (G, "p.tw[k*step]", "p.tw[k+0*step]", "fft: twiddle index without the stride"),
 (G, "r |= 1 << (bits - 1 - b)", "r |= 1 << b", "fft: no bit reversal"),
 (G, "	for i := range a {\n		a[i] = complex(real(a[i]), -imag(a[i]))\n	}\n	p.forward(a)", "	p.forward(a)", "fft: the inverse does not conjugate first"),
 (G, "	s := 1 / float64(p.n)", "	s := 2 / float64(p.n)", "fft: inverse scale of 2/N"),
 (G, "s, c := math.Sincos(-2 * math.Pi * float64(k) / float64(n))", "s, c := math.Sincos(-math.Pi * float64(k) / float64(n))", "fft: twiddles at half the angle"),
 # ---- convolution: partitioning
 (G, "for i := 0; i < P && k*P+i < m; i++ {", "for i := 0; i < P-1 && k*P+i < m; i++ {", "conv: the last tap of every partition is dropped"),
 (G, "for i := 0; i < P && j*P+i < n; i++ {", "for i := 0; i < P-1 && j*P+i < n; i++ {", "conv: the last frame of every input block is dropped"),
 (G, "sp := fdl[(j-k)%np]", "sp := fdl[(j-k+1)%np]", "conv: the delay line is read one block late"),
 (G, "for k := 0; k < np && k <= j; k++ {", "for k := 0; k < np-1 && k <= j; k++ {", "conv: the last partition is never used"),
 (G, "wet[base+i] += real(acc[i])", "wet[base+i] = real(acc[i])", "conv: blocks replace each other instead of overlapping"),
 (G, "		jmax = nb + np - 1 // later blocks are exactly zero", "		jmax = nb + np - 2 // later blocks are exactly zero", "conv: the last output block is not computed"),
 (G, "	jmax := (total + P - 1) / P\n", "	jmax := (total + P - 2) / P\n", "conv: one frame past a block boundary is lost"),
 (G, "		for i := range cur {\n			cur[i] = 0\n		}\n", "", "conv: a recycled spectrum is not cleared"),
 (G, "		if j < nb {\n			for i", "		if j < nb-1 {\n			for i", "conv: the last input block is ignored"),
 (G, "out[2*t+c] = (1-mix)*dry + mix*wet[t]\n		}\n	}\n	return out\n}\n\n// ----------------------------------------------------------------", "out[2*t+c] = (1-mix)*dry + wet[t]\n		}\n	}\n	return out\n}\n\n// ----------------------------------------------------------------", "conv: the mix does not scale the wet signal"),
 (G, "out[2*t+c] = (1-mix)*dry + mix*wet[t]", "out[2*t+c] = dry + mix*wet[t]", "conv: the mix does not scale the dry signal"),
 (G, "			if t < n {\n				dry = xs[t]\n			}", "			if t < n-1 {\n				dry = xs[t]\n			}", "conv: the last dry frame is dropped"),
 (G, "			hs[i] = ir[2*i+c]", "			hs[i] = ir[2*i]", "conv: the left response is used on both sides"),
 (G, "			xs[i] = x[2*i+c]", "			xs[i] = x[2*i]", "conv: the left signal is used on both sides"),
 (G, "	total := n + fxFrames(tailMs, rate)\n	out := make([]float64, total*2)\n	for c := 0; c < 2; c++ {\n		xs", "	total := n + fxFrames(tailMs, rate) + 1\n	out := make([]float64, total*2)\n	for c := 0; c < 2; c++ {\n		xs", "conv: one frame too many"),
 # ---- convolution: validation
 (G, "len(ir)/2 > convMaxIR", "len(ir)/2 > 2*convMaxIR", "conv: the response limit moved"),
 (G, "mix < 0 || mix > 1 || tail < 0 || tail > 60000 {\n			fail(\"invalid convolution\")", "mix < 0 || mix > 2 || tail < 0 || tail > 60000 {\n			fail(\"invalid convolution\")", "conv: the mix limit moved"),
 (G, "mix < 0 || mix > 1 || tail < 0 || tail > 60000 {\n			fail(\"invalid convolution\")", "mix < 0 || mix > 1 || tail < -1 || tail > 60000 {\n			fail(\"invalid convolution\")", "conv: a negative tail is accepted"),
 (G, "mix < 0 || mix > 1 || tail < 0 || tail > 60000 {\n			fail(\"invalid convolution\")", "mix < 0 || mix > 1 || tail < 0 || tail > 600000 {\n			fail(\"invalid convolution\")", "conv: the tail limit moved"),
 (G, "		if len(ir) == 0 {\n			fail(\"empty impulse response\")\n		}\n", "", "conv: an empty response is accepted"),
 # ---- modulated delay
 (G, "	w0 = -mu * (mu - 1) * (mu - 2) / 6", "	w0 = mu * (mu - 1) * (mu - 2) / 6", "modfx: sign of the first weight"),
 (G, "	w1 = (mu + 1) * (mu - 1) * (mu - 2) / 2", "	w1 = (mu + 1) * (mu - 1) * (mu - 2) / 3", "modfx: scale of the second weight"),
 (G, "	w2 = -(mu + 1) * mu * (mu - 2) / 2", "	w2 = -(mu + 1) * mu * (mu - 2) / 3", "modfx: scale of the third weight"),
 (G, "	w3 = (mu + 1) * mu * (mu - 1) / 6", "	w3 = (mu + 1) * mu * (mu - 1) / 4", "modfx: scale of the fourth weight"),
 (G, "			if i := i0; i >= 0 {", "			if i := i0; i > 0 {", "modfx: frame 0 is never read by the main tap"),
 (G, "			if i := i0 + 2; i >= 0 {\n				s += w3 * d[i]", "			if i := i0 + 2; i >= 1 {\n				s += w3 * d[i]", "modfx: frame 0 is never read by the last tap"),
 (G, "math.Sin(2*math.Pi*lfoHz*float64(t)/fr+ph)", "math.Sin(math.Pi*lfoHz*float64(t)/fr+ph)", "modfx: the sweep is half as fast"),
 (G, "math.Sin(2*math.Pi*lfoHz*float64(t)/fr+ph)", "math.Sin(2*math.Pi*lfoHz*float64(t)/fr-ph)", "modfx: the right side lags instead of leading"),
 (G, "			ph = spreadDeg * math.Pi / 180", "			ph = spreadDeg * math.Pi / 360", "modfx: spread in half degrees"),
 (G, "			ph = spreadDeg * math.Pi / 180", "			ph = spreadDeg * 180 / math.Pi", "modfx: spread in the wrong unit"),
 (G, "* fr / 1000\n			p := float64(t) - D", "* fr / 100\n			p := float64(t) - D", "modfx: delay ten times too long"),
 (G, "			p := float64(t) - D\n", "			p := float64(t) - D - 1\n", "modfx: the read is one frame early"),
 (G, "			d[t] = in + fb*s", "			d[t] = in", "modfx: no feedback"),
 (G, "			d[t] = in + fb*s", "			d[t] = in - fb*s", "modfx: negative feedback"),
 (G, "			out[2*t+c] = (1-mix)*in + mix*s", "			out[2*t+c] = in + mix*s", "modfx: the dry signal is not scaled"),
 (G, "			out[2*t+c] = (1-mix)*in + mix*s", "			out[2*t+c] = (1-mix)*in + s", "modfx: the mix does not scale the wet signal"),
 (G, "				in = x[2*t+c]", "				in = x[2*t]", "modfx: the left input is used on both sides"),
 (G, "	total := n + fxFrames(tailMs, rate)\n	out := make([]float64, total*2)\n	fr := float64(rate)", "	total := n + fxFrames(tailMs, rate) - 1\n	out := make([]float64, total*2)\n	fr := float64(rate)", "modfx: the tail is a frame short"),
 (G, "(base-depth)*float64(rate)/1000 < 3", "(base-depth)*float64(rate)/1000 < 2", "modfx: minimum delay of 2 frames"),
 (G, "base > 100 || depth < 0 || depth > base", "base > 1000 || depth < 0 || depth > base", "modfx: base limit moved"),
 (G, "|| depth < 0 || depth > base ||", "|| depth < 0 || depth > 2*base ||", "modfx: depth may exceed the base"),
 (G, "lfo < 0 || lfo > 20 ||", "lfo < 0 || lfo > 200 ||", "modfx: sweep rate limit moved"),
 (G, "fb < -0.98 || fb > 0.98", "fb < -0.98 || fb > 1.5", "modfx: positive feedback limit moved"),
 (G, "fb < -0.98 || fb > 0.98", "fb < -1.5 || fb > 0.98", "modfx: negative feedback limit moved"),
 (G, "spread < -360 || spread > 360", "spread < -360 || spread > 3600", "modfx: spread limit moved"),
 (G, "tail < 0 || tail > 30000 {\n			fail(\"invalid modulated delay\")", "tail < 0 || tail > 300000 {\n			fail(\"invalid modulated delay\")", "modfx: tail limit moved"),
 (G, "math.IsNaN(base+depth+lfo+spread+fb+mix+tail) || math.IsInf(base+depth+lfo+spread+fb+mix+tail, 0) ||", "math.IsNaN(base+depth+lfo+spread+fb+mix+tail) ||", "modfx: infinity is not refused as such"),
 # ---- the room library
 (L, "sp_pw(b0, abs(n - q)) * sp_pw(b1, abs(n))", "sp_pw(b1, abs(n - q)) * sp_pw(b0, abs(n))", "images: the two walls of an axis swapped"),
 (L, "let d = abs((1 - 2 * q) * s + 2 * n * l - m);", "let d = abs(s + 2 * n * l - m);", "images: the mirrored images are missing"),
 (L, "let nmax = floor(rmax / (2 * l)) + 2;", "let nmax = floor(rmax / (2 * l));", "images: the outer ring of cells is missing"),
 (L, "let nmax = floor(rmax / (2 * l)) + 2;", "let nmax = floor(rmax / (2 * l)) + 1;", "images: one cell fewer than needed"),
 (L, "let b0 = sqrt(1 - a0); let b1 = sqrt(1 - a1);", "let b0 = 1 - a0; let b1 = 1 - a1;", "images: energy absorption used as pressure"),
 (L, "push(out, d); push(out, cxy * az[k + 1] / (k4 * d));", "push(out, d); push(out, cxy * az[k + 1] / (k4 * d * d));", "images: spreading as 1/r squared"),
 (L, "let k4 = 4 * sp_pi();", "let k4 = 2 * sp_pi();", "images: 2 pi d instead of 4 pi d"),
 (L, "  let dx = src[0] - mic[0]; let dy = src[1] - mic[1]; let dz = src[2] - mic[2];\n  if dx * dx + dy * dy + dz * dz < 0.000001", "  let dx = src[0] - mic[0]; let dy = src[1] - mic[1]; let dz = src[2] - mic[2];\n  if dx * dx + dy * dy < 0.000001", "images: the height is ignored when asking if the points coincide"),
 (L, "if p[0] <= 0 { return 0; } if p[0] >= r[0] { return 0; }", "if p[0] < 0 { return 0; } if p[0] >= r[0] { return 0; }", "images: a point on the wall x = 0 is inside"),
 (L, "if p[2] <= 0 { return 0; } if p[2] >= r[2] { return 0; }", "if p[2] <= 0 { return 0; } if p[2] > r[2] { return 0; }", "images: a point on the ceiling is inside"),
 (L, "let tau = img[i] * rate / c;", "let tau = img[i] * rate / c + 0.5;", "render: half a sample late"),
 (L, "let f = floor(tau); let s = f - 3;", "let f = floor(tau); let s = f - 2;", "render: the first tap of the interpolator is missing"),
 (L, "while s <= f + 4 {", "while s <= f + 3 {", "render: the last tap of the interpolator is missing"),
 (L, "h = sin(pi * t) / (pi * t);", "h = sin(t) / t;", "render: the sinc has the wrong width"),
 (L, "out[s] = out[s] + a * h * 0.5 * (1 + cos(pi * t / 4));", "out[s] = out[s] + a * h * (1 + cos(pi * t / 4));", "render: window not halved"),
 (L, "out[s] = out[s] + a * h * 0.5 * (1 + cos(pi * t / 4));", "out[s] = out[s] + a * h * 0.5 * (1 + cos(pi * t / 8));", "render: window twice as wide"),
 (L, "if abs(t) > 0.000000000001 { h = sin(pi * t) / (pi * t); }", "if abs(t) > 0.1 { h = sin(pi * t) / (pi * t); }", "render: the sinc is 1 near the centre"),
 (L, "return sp_render(sp_images(r, src, mic, sp_c() * (n + 8) / rate), rate, n);", "return sp_render(sp_images(r, src, mic, sp_c() * n / rate), rate, n);", "ir: images reaching the end through their taps are cut"),
 (L, "return 24 * log(10) * sp_volume(r) / (sp_c() * a);", "return 12 * log(10) * sp_volume(r) / (sp_c() * a);", "sabine: constant"),
 (L, "return 24 * log(10) * sp_volume(r) / (0 - sp_c() * s * log(1 - m));", "return 24 * log(10) * sp_volume(r) / (0 - sp_c() * s * log(1 - m) * 2);", "eyring: constant"),
 (L, "return sx * (r[3] + r[4]) + sy * (r[5] + r[6]) + sz * (r[7] + r[8]);", "return sx * (r[3] + r[4]) + sy * (r[7] + r[8]) + sz * (r[5] + r[6]);", "absorption: floor and walls swapped"),
 (L, "let sx = r[1] * r[2]; let sy = r[0] * r[2]; let sz = r[0] * r[1];", "let sx = r[1] * r[2]; let sy = r[0] * r[1]; let sz = r[0] * r[2];", "absorption: wall areas swapped"),
 (L, "o[i] = 10 * log(max(e[i], 1e-300) / acc) / log(10);", "o[i] = 20 * log(max(e[i], 1e-300) / acc) / log(10);", "edc: amplitude decibels for energy"),
 (L, "return 0 - 60 / slope;", "return 0 - 30 / slope;", "rt60: extrapolated to 30 dB"),
 (L, "if edc[t] <= hi_db { if edc[t] >= lo_db {", "if edc[t] <= hi_db { if edc[t] >= lo_db - 10 {", "rt60: the window reaches ten decibels lower"),
 (L, "  let n = len(y) / 2 - frames;\n  if n < 0", "  let n = len(y) / 2 - frames - 1;\n  if n < 0", "drop: one frame too many removed"),
 (L, "fn sp_chorus(x, rate) { return audio_modfx(x, rate, 20, 4, 0.8, 90, 0, 0.5, 100); }", "fn sp_chorus(x, rate) { return audio_modfx(x, rate, 20, 4, 0.8, 90, 0, 1, 100); }", "chorus preset: fully wet"),
]
EQUIVALENT = [  # argued to compute the same thing
 (G, "len(x)/2+fxFrames(tail, rate) > convMaxTotal {\n			fail(\"convolution output too long\")", "len(x)/2+fxFrames(tail, rate) > 4*convMaxTotal {\n			fail(\"convolution output too long\")", "conv: the output limit moved (unreachable: NEX arrays stop at 8,000,000 frames and the longest tail adds 11,520,000)"),
 (G, "	for p < convMaxPart && 4*p < m {", "	for p < convMaxPart && 2*p < m {", "conv: another partition length (the result does not depend on it)"),
 (G, "s, c := math.Sincos(-2 * math.Pi * float64(k) / float64(n))", "s, c := math.Sincos(2 * math.Pi * float64(k) / float64(n))", "fft: both transforms use the opposite sign (the convolution theorem holds either way)"),
 (G, "		a[i] = complex(real(a[i])*s, -imag(a[i])*s)", "		a[i] = complex(real(a[i])*s, imag(a[i])*s)", "fft: the imaginary part of the inverse (only the real part is read)"),
 (G, "	if jmax < 0 {\n		jmax = 0\n	}\n", "", "conv: jmax cannot be negative (total >= 0)"),
]
ALL = []

def apply(work, file, old, new):
    p = work / file; s = p.read_text(); assert s.count(old) == 1, (file, old[:60]); p.write_text(s.replace(old, new))

def one(i):
    file, old, new, what = ALL[i]
    with tempfile.TemporaryDirectory(prefix="space2_mut_") as w:
        work = Path(w)
        shutil.copytree(ROOT / "cmd" / "nex", work / "cmd" / "nex")
        shutil.copytree(ROOT / "lib", work / "lib")
        shutil.copytree(ROOT / "tests", work / "tests", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(ROOT / "go.mod", work / "go.mod")
        apply(work, file, old, new)
        exe = work / "nex"
        b = subprocess.run([GO, "build", "-o", str(exe), "./cmd/nex"], cwd=work, capture_output=True, text=True)
        if b.returncode != 0:
            return i, "BUILD FAILED", b.stderr.strip()[:300]
        env = {**os.environ, "NEX_NO_UPDATE": "1", "NEX": str(exe)}
        def stage(name, cmd, timeout):
            try:
                r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, env=env, timeout=timeout)
            except subprocess.TimeoutExpired:
                return f"{name} timed out"
            if r.returncode != 0:
                return f"{name}: " + (r.stderr.strip().splitlines() or r.stdout.strip().splitlines() or ["?"])[-1][:100]
            return None
        for name, cmd, to in (("space2.nex", [str(exe), "run", str(work / "tests" / "space2.nex")], 300),
                              ("check --quick", [sys.executable, str(work / "tests" / "space2_check.py"), "--quick"], 600),
                              ("check", [sys.executable, str(work / "tests" / "space2_check.py")], 900)):
            res = stage(name, cmd, to)
            if res: return i, "caught", res
        return i, "SURVIVED", what

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ALL[:] = M + (EQUIVALENT if "--equivalent" in sys.argv else [])
    for i, (f, old, new, what) in enumerate(ALL):
        s = (ROOT / f).read_text()
        assert s.count(old) == 1, f"mutant {i} ({what}): pattern occurs {s.count(old)} times in {f}: {old[:80]!r}"
    print(f"{len(ALL)} mutants, every pattern matches the source exactly once")
    if "--list" in sys.argv:
        return
    todo = [int(a) for a in args] or list(range(len(ALL)))
    caught = survived = 0
    for i in todo:
        i, status, info = one(i)
        print(f"{i:3d} {status:<13} {ALL[i][3]:<66} {info if status != 'SURVIVED' else ''}", flush=True)
        if status == "caught": caught += 1
        else: survived += 1
    print(f"mutants caught {caught}, survived or failed to build {survived}, of {len(todo)}")
    sys.exit(1 if survived else 0)

if __name__ == "__main__":
    main()
