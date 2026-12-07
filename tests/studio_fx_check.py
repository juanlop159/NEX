#!/usr/bin/env python3
"""Independent check of the effects kernels: audio_delay, audio_reverb, audio_gate.

 * Delay and reverb: the kernel's impulse response is Fourier-transformed here and
   compared with the transfer function written down analytically (delay line with
   feedback; Freeverb's eight damped combs, four allpass stages and stereo mix).
   Nothing in that check runs a time-domain loop, so it does not share a structure
   with the kernels.
 * Gate: a reference written here with numpy in a different formulation (the gate is
   open when the last loud frame is within the hold window), plus the exact hold time.
 * Refusals: every bad argument stops the program with a message.
"""
import math, os, shutil, struct, subprocess, sys, tempfile, wave
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NEX = os.environ.get("NEX") or str(ROOT / "bin" / ("nex-darwin-arm64" if sys.platform == "darwin" else "nex-linux-amd64"))
ENV = {**os.environ, "NEX_NO_UPDATE": "1"}
IO = ROOT / "tests" / "studio_fx_io.nex"

def write_wav(p, rate, l, r):
    with wave.open(str(p), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(rate)
        fr = bytearray()
        for a, b in zip(l, r):
            fr += struct.pack("<hh", max(-32768, min(32767, round(a * 32767))), max(-32768, min(32767, round(b * 32767))))
        w.writeframes(bytes(fr))

def read_wav(p):
    with wave.open(str(p), "rb") as w:
        n = w.getnframes(); raw = w.readframes(n)
    v = np.array(struct.unpack("<" + "h" * (n * 2), raw)) / 32768
    return v[0::2], v[1::2]

def run(d, mode, *args):
    return subprocess.run([NEX, "run", str(IO), str(mode), *[str(a) for a in args]], cwd=d, capture_output=True, text=True, env=ENV)

def values(d, mode, *args):
    r = run(d, mode, *args); assert r.returncode == 0, r.stderr
    v = np.array([float(x) for x in r.stdout.split()])
    return v[0::2], v[1::2]

def impulse(d, rate, n=1):
    x = np.zeros(n); x[0] = 1.0
    write_wav(d / "in.wav", rate, x, x)
    return read_wav(d / "in.wav")[0][0]    # 16-bit: 32767/32768, the exact amplitude NEX reads

def frames(ms, rate): return int(math.floor(ms * rate / 1000 + 0.5))

def check_delay(d):
    rate = 8000; amp = impulse(d, rate)
    cases = [(12, 20, 0.5, 0, 1.0), (7, 7, 0.8, 1500, 0.4), (30, 10, 0.3, 0, 0.7)]
    worst = 0.0
    for lms, rms, fb, damp, mix in cases:
        tail = 6000
        L, R = values(d, 0, lms, rms, fb, damp, mix, tail)
        n = len(L); assert n == 1 + frames(tail, rate)
        # input is a unit impulse in both channels. Transfer function of d[t] = x[t] + fb * lp(d[t-D]), wet = d[t-D]
        w = 2 * np.pi * np.arange(n) / n
        z1 = np.exp(-1j * w)
        for out, ms in ((L, lms), (R, rms)):
            D = frames(ms, rate)
            F = np.ones(n, dtype=complex)
            if damp > 0:
                c = math.exp(-2 * math.pi * damp / rate); F = (1 - c) / (1 - c * z1)
            H = amp * ((1 - mix) + mix * z1 ** D / (1 - fb * F * z1 ** D))
            err = np.max(np.abs(np.fft.fft(out) - H))
            worst = max(worst, err)
            assert err < 1e-7, (lms, rms, fb, damp, mix, err)
    print(f"delay: transfer function agrees, worst error {worst:.1e}")

def check_reverb(d):
    combs = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617]; aps = [556, 441, 341, 225]
    worst = 0.0
    for rate, tail, room, damp, width, mix in [(8000, 12000, 0.2, 0.3, 1.0, 1.0), (8000, 12000, 0.5, 0.5, 0.0, 0.6), (8000, 12000, 0.4, 0.1, 0.7, 1.0), (22050, 3000, 0.2, 0.3, 0.9, 1.0)]:
        amp = impulse(d, rate)
        L, R = values(d, 1, room, damp, width, mix, tail)
        n = len(L); w = 2 * np.pi * np.arange(n) / n; z1 = np.exp(-1j * w)
        fb = room * 0.28 + 0.7; F = (1 - damp) / (1 - damp * z1); sc = rate / 44100
        # The allpass acts on the summed signal: out = bo - in, bo = z^-L (in + 0.5 bo)  =>  H = (1.5 z^-L - 1) / (1 - 0.5 z^-L)
        def side2(extra):
            S = np.zeros(n, dtype=complex)
            for l in combs:
                zl = z1 ** math.floor((l + extra) * sc + 0.5); S += zl / (1 - fb * F * zl)
            for l in aps:
                zl = z1 ** math.floor((l + extra) * sc + 0.5); S = S * (1.5 * zl - 1) / (1 - 0.5 * zl)
            return S
        # input to the combs is (L + R) * 0.015 = 0.03 for a unit impulse in both channels
        a = 0.03 * amp * side2(0); b = 0.03 * amp * side2(23)
        w1 = width / 2 + 0.5; w2 = (1 - width) / 2
        HL = (1 - mix) * amp + mix * 3 * (a * w1 + b * w2); HR = (1 - mix) * amp + mix * 3 * (b * w1 + a * w2)
        err = max(np.max(np.abs(np.fft.fft(L) - HL)), np.max(np.abs(np.fft.fft(R) - HR)))
        worst = max(worst, err)
        assert err < 1e-6, (room, damp, width, mix, err)
    print(f"reverb: transfer function agrees, worst error {worst:.1e}")

def ref_gate(x, y, rate, th, at, hold, rl, rg):
    n = len(x); H = frames(hold, rate)
    ca = math.exp(-1 / (rate * at / 1000)); cr = math.exp(-1 / (rate * rl / 1000))
    loud = np.maximum(np.abs(x), np.abs(y)) >= 10 ** (th / 20)    # stereo-linked: the louder channel decides
    idx = np.where(loud, np.arange(n), -10 ** 9); last = np.maximum.accumulate(idx)
    open_ = (np.arange(n) - last) <= H
    closed = 10 ** (rg / 20); g = closed; out = np.zeros(n); out2 = np.zeros(n)
    for t in range(n):
        target = 1.0 if open_[t] else closed
        c = ca if target > g else cr
        g = c * g + (1 - c) * target; out[t] = g; out2[t] = g
    return x * out, y * out2

def check_gate(d):
    rate = 8000; n = 6000; t = np.arange(n) / rate
    amp = np.where((np.arange(n) >= 1500) & (np.arange(n) < 2500), 0.7, 0.01)
    x = amp * np.sin(2 * np.pi * 330 * t); write_wav(d / "in.wav", rate, x, x)
    xq, _ = read_wav(d / "in.wav")     # exactly what NEX reads
    for th, at, hold, rl, rg in [(-20, 2, 25, 60, -60), (-30, 0.5, 80, 20, -30), (-26, 5, 0, 100, -80)]:
        L, R = values(d, 2, th, at, hold, rl, rg)
        rl_, rr_ = ref_gate(xq, xq, rate, th, at, hold, rl, rg)
        err = max(np.max(np.abs(L - rl_)), np.max(np.abs(R - rr_))); assert err < 1e-9, (th, at, hold, rl, rg, err)
    # stereo link: left stays quiet, right carries the burst; the gate opens for both channels
    write_wav(d / "in.wav", rate, np.full(n, 0.01) * np.sin(2 * np.pi * 330 * t), x)
    lq, rq = read_wav(d / "in.wav"); L, R = values(d, 2, -20, 2, 25, 60, -60)
    rl_, rr_ = ref_gate(lq, rq, rate, -20, 2, 25, 60, -60)
    assert max(np.max(np.abs(L - rl_)), np.max(np.abs(R - rr_))) < 1e-9
    assert np.max(np.abs(L[1700:2400])) > 0.009      # the quiet left channel passes at about full level while the right is loud
    write_wav(d / "in.wav", rate, x, x); xq, _ = read_wav(d / "in.wav")
    # the open window is exactly `hold` frames after the last loud frame: with a 1 ms attack and a very slow release
    # the gain never rises again once the burst is over, and falls at the release rate
    L, _ = values(d, 2, -20, 0.01, 100, 5000, -60)
    # with release 5 s the gain is still ~1 long after the burst, so the quiet tail of the signal passes
    assert np.max(np.abs(L[4000:5000])) > 0.9 * np.max(np.abs(xq[4000:5000]))
    # range 0 dB leaves the signal untouched
    L, _ = values(d, 2, -20, 2, 25, 60, 0)
    assert np.max(np.abs(L - xq)) < 1e-9
    print("gate: reference agrees, hold and range behave")

def check_refusals(d):
    rate = 8000; impulse(d, rate, 100)
    for mode in list(range(10, 23)):
        r = run(d, mode)
        assert r.returncode != 0 and r.stderr.strip(), f"mode {mode} was not refused"
    print("refusals: 13 bad calls stopped with a message")

def main():
    d = Path(tempfile.mkdtemp(prefix="studio_fx_"))
    try:
        check_delay(d); check_reverb(d); check_gate(d); check_refusals(d)
        print("studio fx check: all pass")
    finally:
        shutil.rmtree(d, ignore_errors=True)

if __name__ == "__main__":
    main()
