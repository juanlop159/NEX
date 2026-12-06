#!/usr/bin/env python3
"""Pitch of every instrument voice, measured by FFT with parabolic interpolation
(independent of the synthesis code). Tolerances in cents are per model:
exact oscillators 0.5, the plucked string 4, the piano (stiff string) 8,
the chorused pad 1 (spectral centre of its two detuned oscillators)."""
import math, os, shutil, struct, subprocess, sys, tempfile, wave
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NEX = os.environ.get("NEX") or str(ROOT / "bin" / ("nex-darwin-arm64" if sys.platform == "darwin" else "nex-linux-amd64"))
DRV = ROOT / "tests" / "studio_voice_io.nex"
NAMES = {0: "sine", 1: "pluck", 2: "pad", 3: "bell", 4: "bass", 5: "piano"}
TOL = {0: 0.5, 1: 4.0, 2: 1.0, 3: 0.5, 4: 0.5, 5: 8.0}      # the pad is two oscillators 5.8 cents apart on purpose (a chorus): its pitch is the centre of the pair

def render(d, kind, f, dur):
    r = subprocess.run([NEX, "run", str(DRV), str(kind), str(f), str(dur)], cwd=d, capture_output=True, text=True, env={**os.environ, "NEX_NO_UPDATE": "1"})
    assert r.returncode == 0, r.stderr
    with wave.open(str(d / "voice.wav"), "rb") as w:
        n = w.getnframes(); raw = w.readframes(n)
    return np.array(struct.unpack("<" + "h" * (n * 2), raw), dtype=float)[0::2] / 32768

def f0(x, rate, lo, hi):
    seg = x * np.hanning(len(x)); N = 1 << 19
    S = np.abs(np.fft.rfft(seg, N)); fr = np.arange(len(S)) * rate / N
    sel = (fr >= lo) & (fr <= hi); i = np.argmax(np.where(sel, S, 0))
    a, b, c = np.log(S[i - 1] + 1e-12), np.log(S[i] + 1e-12), np.log(S[i + 1] + 1e-12)
    p = 0.5 * (a - c) / (a - 2 * b + c)
    return (i + p) * rate / N

def centroid(x, rate, f):
    seg = x * np.hanning(len(x)); N = 1 << 19
    S = np.abs(np.fft.rfft(seg, N)) ** 2; fr = np.arange(len(S)) * rate / N
    sel = (fr >= f * 0.985) & (fr <= f * 1.015)
    return float(np.sum(S[sel] * fr[sel]) / np.sum(S[sel]))

def main():
    d = Path(tempfile.mkdtemp(prefix="studio_voice_")); worst = {}
    try:
        for kind in range(6):
            for f in (110.0, 261.6256, 440.0, 880.0, 1760.0):
                x = render(d, kind, f, 1.0)
                lo_s, hi_s = int(0.08 * 48000), int(0.5 * 48000)
                if kind == 2:
                    lo_s, hi_s = int(0.1 * 48000), int(0.98 * 48000)
                est = centroid(x[lo_s:hi_s], 48000, f) if kind == 2 else f0(x[lo_s:hi_s], 48000, f * 0.8, f * 1.25)
                cents = 1200 * math.log2(est / f)
                worst[kind] = max(worst.get(kind, 0), abs(cents))
                assert abs(cents) <= TOL[kind], (NAMES[kind], f, round(cents, 3))
                assert np.max(np.abs(x)) <= 0.8 + 1e-3 and np.max(np.abs(x)) >= 0.78, (NAMES[kind], f, np.max(np.abs(x)))
                assert np.max(np.abs(x[-48:])) < 2e-3, (NAMES[kind], "does not end in silence")
        print("voices: pitch error in cents, worst over 5 registers: " + ", ".join(f"{NAMES[k]} {worst[k]:.2f}" for k in range(6)))
        # a note that ends sounds for its length and then dies: the sine at 0.3 s has no energy after the release
        x = render(d, 0, 440, 0.3)
        assert abs(len(x) - 0.34 * 48000) <= 1, len(x)                  # the note plus a 40 ms release
        assert np.max(np.abs(x[int(0.3 * 48000):int(0.3 * 48000) + 48])) > 0.02 and np.max(np.abs(x[-24:])) < 2e-3   # still ringing at the note end, dead at the end of the tail
        assert np.max(np.abs(x[int(0.1 * 48000):int(0.28 * 48000)])) > 0.7
        print("voices: a 0.3 s note sounds for 0.3 s, then dies within its 40 ms release")
        print("studio voice check: ok")
    finally:
        shutil.rmtree(d, ignore_errors=True)

main()
