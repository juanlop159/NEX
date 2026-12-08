#!/usr/bin/env python3
"""Independent check of the SPACE 2 kernels and lib/space.nex: audio_gate2, audio_convolve, audio_modfx and the rooms by images.

 * Gate: a reference written here with numpy and scipy (the sidechain filters are scipy.signal Butterworth sections designed by
   the bilinear transform, the kernel runs RBJ biquads: two derivations of one filter), with the open window computed as
   "the last loud frame is within hold". With lookahead 0 and both filters off the output text is compared with audio_gate's,
   character by character.
 * Convolution: against the exact integer convolution (16 bit samples are integers over 32768, so the sum is exact in int64),
   against numpy's direct float64 convolution and scipy's FFT convolution; the errors of all three are measured and printed.
   Large cases are spot checked at random frames with exact integer dot products. Sizes around every partition boundary.
 * Modulated delay: the transfer function of the fixed line (whole and fractional delays, with feedback) against the closed form,
   the modulated line against numpy (second barycentric form, not Lagrange weights), a sine against sin(w (t - D(t))) with the
   interpolation error bound of cubic Lagrange, and the Doppler shift measured with a Hilbert transform.
 * Rooms: the impulse response against a numpy implementation of the closed formula and against a mirror-by-mirror
   construction written here; reverberation times against Sabine, Eyring and a direction-averaged decay computed by quadrature.
 * Refusals and adversarial inputs: every bad argument stops the program with a message.

    python3 tests/space2_check.py            all of it
    python3 tests/space2_check.py --bench    also one timing of the convolution (a single measurement, never repeated)
"""
import math, os, shutil, struct, subprocess, sys, tempfile, wave
from fractions import Fraction
from pathlib import Path
import numpy as np
import scipy.signal as ss

ROOT = Path(__file__).resolve().parents[1]
NEX = os.environ.get("NEX") or str(ROOT / "bin" / ("nex-darwin-arm64" if sys.platform == "darwin" else "nex-linux-amd64"))
ENV = {**os.environ, "NEX_NO_UPDATE": "1"}
IO = ROOT / "tests" / "space2_io.nex"
FXIO = ROOT / "tests" / "studio_fx_io.nex"
C = 343.0
Q = 32768

def write_wav(p, rate, l, r):
    q = lambda a: np.clip(np.round(np.asarray(a) * 32767), -32768, 32767).astype("<i2")
    data = np.empty(len(l) * 2, dtype="<i2"); data[0::2] = q(l); data[1::2] = q(r)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(rate); w.writeframes(data.tobytes())

def read_wav(p):
    with wave.open(str(p), "rb") as w:
        n = w.getnframes(); raw = w.readframes(n)
    v = np.frombuffer(raw, dtype="<i2").astype(np.int64)
    return v[0::2], v[1::2]       # integers: sample = integer / 32768

def run(d, mode, *args, io=IO, timeout=600):
    return subprocess.run([NEX, "run", str(io), str(mode), *[repr(a) if isinstance(a, float) else str(a) for a in args]],
                          cwd=d, capture_output=True, text=True, env=ENV, timeout=timeout)

def flat(d, mode, *args, io=IO):
    r = run(d, mode, *args, io=io); assert r.returncode == 0, r.stderr
    return np.array(r.stdout.split(), dtype=float)

def pair(d, mode, *args):
    v = flat(d, mode, *args); return v[0::2], v[1::2]

def frames(ms, rate): return int(math.floor(ms * rate / 1000 + 0.5))

QUICK = "--quick" in sys.argv        # the mutation runner: the same checks on smaller cases
REPORT = []
def say(s):
    REPORT.append(s); print(s, flush=True)

# ---------------------------------------------------------------------------------------------------------------- gate
def ref_gate2(xl, xr, kl, kr, rate, th, at, hold, rl, rg, look, hp, lp):
    n = len(xl); H = frames(hold, rate); L = frames(look, rate)
    def filt(a):
        if hp > 0: a = ss.sosfilt(ss.butter(2, hp, "highpass", fs=rate, output="sos"), a)
        if lp > 0: a = ss.sosfilt(ss.butter(2, lp, "lowpass", fs=rate, output="sos"), a)
        return a
    kl, kr = filt(kl), filt(kr)
    lvl = np.maximum(np.abs(kl), np.abs(kr))
    total = n + L
    loud = np.zeros(total, dtype=bool); loud[:n] = lvl >= 10 ** (th / 20)       # the sidechain is silent after its end
    idx = np.where(loud, np.arange(total), -10 ** 9); last = np.maximum.accumulate(idx)
    open_ = (np.arange(total) - last) <= H
    ca = math.exp(-1 / (rate * at / 1000)); cr = math.exp(-1 / (rate * rl / 1000)); closed = 10 ** (rg / 20)
    g = closed; gain = np.zeros(total)
    for t in range(total):
        target = 1.0 if open_[t] else closed
        c = ca if target > g else cr
        g = c * g + (1 - c) * target; gain[t] = g
    yl = np.zeros(total); yr = np.zeros(total); yl[L:] = xl; yr[L:] = xr
    return yl * gain, yr * gain

def voice_note(d, kind, hz, sec, amp, rate):
    r = run(d, 5, kind, hz, sec, amp, rate); assert r.returncode == 0, r.stderr
    l, rr = read_wav(d / "out.wav"); return l / Q, rr / Q

def phrase(d, rate, seconds, notes, hum=0.0, floor=0.0, seed=1):
    """notes: (start seconds, kind, hz, duration, amp). The floor is white noise, the hum a 50 Hz tone."""
    n = int(seconds * rate); L = np.zeros(n); R = np.zeros(n)
    for st, kind, hz, dur, amp in notes:
        a, b = voice_note(d, kind, hz, dur, amp, rate); i = int(st * rate); m = min(len(a), n - i)
        L[i:i + m] += a[:m]; R[i:i + m] += b[:m]
    rng = np.random.default_rng(seed); t = np.arange(n) / rate
    L += hum * np.sin(2 * np.pi * 50 * t) + floor * rng.standard_normal(n); R += hum * np.sin(2 * np.pi * 50 * t + 0.3) + floor * rng.standard_normal(n)
    return L, R

def check_gate(d):
    cases = []
    rate = 8000; n = 6000; t = np.arange(n) / rate
    amp = np.where((np.arange(n) >= 1500) & (np.arange(n) < 2500), 0.7, 0.01)
    sig = (amp * np.sin(2 * np.pi * 330 * t), amp * 0.7 * np.sin(2 * np.pi * 330 * t + 1))
    cases.append(("tone burst", rate, sig, None, (-20, 2, 25, 60, -60, 0, 0, 0)))
    cases.append(("tone burst, 20 ms lookahead", rate, sig, None, (-20, 2, 25, 60, -60, 20, 0, 0)))
    cases.append(("tone burst, high-pass 300", rate, sig, None, (-26, 1, 40, 80, -50, 7.5, 300, 0)))
    cases.append(("tone burst, low-pass 900", rate, sig, None, (-26, 1, 40, 80, -50, 0, 0, 900)))
    keyt = (0.9 * np.sin(2 * np.pi * 60 * t), 0.9 * np.sin(2 * np.pi * 60 * t))
    cases.append(("keyed by a 60 Hz tone, band 40..3000, 12 ms", rate, sig, keyt, (-24, 1, 40, 80, -50, 12, 40, 3000)))
    # realistic: notes of audio_voice (a plucked string, a bass) over 50 Hz hum and a noise floor, 16 kHz
    r16 = 16000
    pl = phrase(d, r16, 3.0, [(0.2, 1, 196, 0.5, 0.8), (0.9, 1, 247, 0.4, 0.6), (1.5, 4, 82, 0.6, 0.9), (2.3, 1, 330, 0.3, 0.7)], hum=0.02, floor=0.004)
    for name, p in (("voice phrase, hum under the notes", (-26, 2, 40, 150, -60, 0, 0, 0)),
                    ("voice phrase, 30 ms lookahead", (-26, 2, 40, 150, -60, 30, 0, 0)),
                    ("voice phrase, high-pass 150 against the hum", (-34, 2, 40, 150, -60, 30, 150, 0)),
                    ("voice phrase, band 150..4000", (-32, 1, 60, 200, -70, 15, 150, 4000))):
        cases.append((name, r16, pl, None, p))
    cases.append(("22050 Hz, lookahead of 3.2 ms (70.56 frames, rounds to 71)", 22050, tuple(np.interp(np.arange(0, n * 22050 / 8000) * 8000 / 22050, np.arange(n), a) for a in sig), None, (-20, 2, 25, 60, -60, 3.2, 0, 0)))
    cases.append(("22050 Hz, everything on", 22050, tuple(np.interp(np.arange(0, n * 22050 / 8000) * 8000 / 22050, np.arange(n), a) for a in sig), None, (-20, 2, 25, 60, -60, 3, 200, 5000)))
    worst = 0.0; means = []
    for name, rate, (xl, xr), key, (th, at, hold, rl, rg, look, hp, lp) in cases:
        write_wav(d / "in.wav", rate, xl, xr)
        xi, xj = read_wav(d / "in.wav"); xq, xrq = xi / Q, xj / Q
        kq = (xq, xrq)
        if key is not None:
            write_wav(d / "key.wav", rate, *key); a, b = read_wav(d / "key.wav"); kq = (a / Q, b / Q)
        L, R = pair(d, 0, th, at, hold, rl, rg, look, hp, lp, 1 if key is not None else 0)
        rl_, rr_ = ref_gate2(xq, xrq, kq[0], kq[1], rate, th, at, hold, rl, rg, look, hp, lp)
        assert len(L) == len(rl_), (name, len(L), len(rl_))
        e = max(np.max(np.abs(L - rl_)), np.max(np.abs(R - rr_))); worst = max(worst, e); means.append(np.mean(np.abs(L - rl_)))
        assert e < 1e-9, (name, e)
    say(f"gate2: {len(cases)} cases against numpy/scipy, worst error {worst:.1e}, mean error {np.mean(means):.1e}")
    # the new arguments off: the same text as audio_gate, character by character
    rate = 8000; write_wav(d / "in.wav", rate, *sig)
    for th, at, hold, rl, rg in [(-20, 2, 25, 60, -60), (-30, 0.5, 80, 20, -30), (-26, 5, 0, 100, -80), (-20, 0.01, 100, 5000, 0)]:
        a = run(d, 2, th, at, hold, rl, rg, io=FXIO); b = run(d, 0, th, at, hold, rl, rg, 0, 0, 0, 0)
        assert a.returncode == 0 and b.returncode == 0 and a.stdout == b.stdout, "audio_gate2 with the new arguments off differs from audio_gate"
    say("gate2: lookahead 0, filters off: the 4 outputs equal audio_gate's, same text")
    # what the lookahead is for: the first frame of a hit reaches the output at full level
    x = np.full(6000, 0.01); i0 = 2000
    x[i0:i0 + 400] = 0.8 * np.cos(2 * np.pi * 330 * np.arange(400) / 8000)
    write_wav(d / "in.wav", 8000, x, x)
    for look in (0, 10, 40):
        L, _ = pair(d, 0, -20, 5, 40, 60, -60, look, 0, 0, 0)
        g = L[i0 + frames(look, 8000)] / (np.round(x[i0] * 32767) / Q)
        say(f"gate2: gain on the first frame of the hit, {look:>2} ms lookahead: {20 * math.log10(max(g, 1e-9)):8.2f} dB")
        if look == 0: assert g < 0.05
        if look == 40: assert g > 0.999
    # the filter heard through the gate: a rumble opens an unfiltered detector and not one high-passed above it
    r16 = 16000; t = np.arange(8000) / r16; x = 0.5 * np.sin(2 * np.pi * 50 * t) + 0.02 * np.sin(2 * np.pi * 1000 * t)
    write_wav(d / "in.wav", r16, x, x)
    a, _ = pair(d, 0, -20, 2, 25, 60, -60, 0, 0, 0, 0); b, _ = pair(d, 0, -20, 2, 25, 60, -60, 0, 400, 0, 0)
    assert np.max(np.abs(a[6000:])) > 0.45 and np.max(np.abs(b[6000:])) < 0.5 * 10 ** (-50 / 20)
    say("gate2: a 50 Hz rumble passes an unfiltered detector (peak %.2f) and is shut out by a 400 Hz high-pass (peak %.4f)" % (np.max(np.abs(a[6000:])), np.max(np.abs(b[6000:]))))

# ------------------------------------------------------------------------------------------------------------ convolution
def exact_conv(xi, hi):
    """Exact: the integer convolution of the 16 bit sample values, over 2^30."""
    if len(xi) == 0 or len(hi) == 0: return np.zeros(0)
    return np.convolve(xi.astype(np.int64), hi.astype(np.int64)).astype(np.float64) / (Q * Q)

def conv_ref(xi, hi, mix, tail_frames):
    n = len(xi); total = n + tail_frames
    wet = np.zeros(total); full = exact_conv(xi, hi); k = min(len(full), total); wet[:k] = full[:k]
    dry = np.zeros(total); dry[:n] = xi / Q
    return (1 - mix) * dry + mix * wet

def decaying_ir(n, rate, seed, rt=0.4, pre=0):
    rng = np.random.default_rng(seed); t = np.arange(n) / rate
    h = rng.standard_normal(n) * np.exp(-6.9 * t / rt); h[:pre] = 0; return h / np.max(np.abs(h)) * 0.95

def check_conv(d):
    rate = 8000; rng = np.random.default_rng(7)
    worst_exact = 0.0; worst_np = 0.0; worst_sp = 0.0; sum_err = 0.0; cnt = 0; worst_rel = 0.0
    def case(n, m, mix, tail_ms, what, seedx=1):
        nonlocal worst_exact, worst_np, worst_sp, sum_err, cnt, worst_rel
        r = np.random.default_rng(seedx)
        xl = r.uniform(-1, 1, n); xr = r.uniform(-1, 1, n); hl = decaying_ir(m, rate, seedx + 100); hr = decaying_ir(m, rate, seedx + 200)
        write_wav(d / "in.wav", rate, xl, xr); write_wav(d / "ir.wav", rate, hl, hr)
        xi, xj = read_wav(d / "in.wav"); hi, hj = read_wav(d / "ir.wav")
        tf = frames(tail_ms, rate)
        L, R = pair(d, 1, mix, tail_ms)
        assert len(L) == n + tf, (what, len(L), n + tf)
        for got, xx, hh in ((L, xi, hi), (R, xj, hj)):
            want = conv_ref(xx, hh, mix, tf)
            if len(got) == 0:
                assert len(want) == 0; continue
            e = np.max(np.abs(got - want)) if len(got) else 0.0
            scale = max(np.max(np.abs(want)), 1e-300)
            worst_exact = max(worst_exact, e); worst_rel = max(worst_rel, e / scale); sum_err += np.mean(np.abs(got - want)) if len(got) else 0; cnt += 1
            assert e / scale < 1e-12, (what, n, m, e, scale)
            # the same sum in float64 by numpy (direct) and by scipy (FFT)
            xf, hf = xx / Q, hh / Q
            wd = np.zeros(n + tf); full = np.convolve(xf, hf) if len(xf) else np.zeros(0); k = min(len(full), n + tf); wd[:k] = full[:k]
            dry = np.zeros(n + tf); dry[:n] = xf
            direct = (1 - mix) * dry + mix * wd
            wf = np.zeros(n + tf); fu = ss.fftconvolve(xf, hf) if len(xf) else np.zeros(0); wf[:k] = fu[:k]
            viaf = (1 - mix) * dry + mix * wf
            worst_np = max(worst_np, np.max(np.abs(direct - want)) if len(got) else 0); worst_sp = max(worst_sp, np.max(np.abs(viaf - want)) if len(got) else 0)
    sizes = [(900, 1000, 1.0, 125), (900, 1000, 0.4, 50), (900, 1000, 0.75, 500), (50, 2200, 1.0, 400), (2200, 50, 1.0, 10), (1, 1, 1.0, 0), (130, 65, 0.5, 20),
             (3000, 257, 1.0, 0), (257, 3000, 1.0, 375), (4000, 4000, 1.0, 500), (20000, 6000, 1.0, 250), (6000, 20000, 1.0, 2500)]
    for n_, m_, mix, tl in sizes:
        case(n_, m_, mix, tl, "size")
    # every size around the partition boundaries: P is the power of two at or above m / 4, between 64 and 32768
    nb = 0
    for m_ in ((1, 63, 64, 65, 256, 257, 1025) if QUICK else (1, 2, 63, 64, 65, 255, 256, 257, 258, 511, 512, 513, 1023, 1024, 1025)):
        for n_ in ((0, 1, 64, 65, 129, 300) if QUICK else (0, 1, 63, 64, 65, 127, 128, 129, 300)):
            for mix, tl in ((1.0, 0), (0.5, 40)):
                case(n_, m_, mix, tl, "boundary", seedx=nb); nb += 1
    say(f"convolve: {len(sizes)} sizes and {nb} boundary cases against the exact integer convolution:")
    say(f"          worst error {worst_exact:.1e} (relative to the largest sample {worst_rel:.1e}), mean {sum_err / cnt:.1e};"
        f" numpy direct float64 {worst_np:.1e}, scipy fftconvolve {worst_sp:.1e}, against the same exact sum")
    # large cases, spot checked at random frames with exact integer dot products
    for n_, m_, tl in (((20000, 30000, 0), (30000, 300, 100)) if QUICK else ((200000, 100000, 0), (300000, 3000, 2000), (2000, 600000, 1000))):
        rr = np.random.default_rng(n_ + m_)
        xl = rr.uniform(-1, 1, n_); xr = rr.uniform(-1, 1, n_); hl = decaying_ir(m_, rate, 1, rt=3.0); hr = decaying_ir(m_, rate, 2, rt=3.0)
        write_wav(d / "in.wav", rate, xl, xr); write_wav(d / "ir.wav", rate, hl, hr)
        xi, xj = read_wav(d / "in.wav"); hi, hj = read_wav(d / "ir.wav")
        step = 997
        v = flat(d, 7, 1.0, float(tl), step); nf = int(v[0]); assert nf == n_ + frames(tl, rate), nf
        q = list(range(0, nf, step)) + list(range(max(nf - 4, 0), nf)); body = v[1:-1]; assert len(body) == 2 * len(q)
        err = 0.0; ref_max = 0.0
        for j, tt in enumerate(q):
            for c, (xx, hh) in enumerate(((xi, hi), (xj, hj))):
                lo = max(0, tt - len(hh) + 1); hi_ = min(n_ - 1, tt)
                if hi_ < lo: want = 0.0
                else: want = float(np.dot(xx[lo:hi_ + 1], hh[tt - np.arange(lo, hi_ + 1)])) / (Q * Q)
                err = max(err, abs(body[2 * j + c] - want)); ref_max = max(ref_max, abs(want))
        assert err < 1e-11, (n_, m_, err)
        say(f"          n = {n_}, m = {m_}: {len(q)} frames spot checked against exact dot products, worst error {err:.1e} (largest sample {ref_max:.1f})")
    # inputs with a full 53 bit significand (made in NEX by an integer generator Python repeats): the exact sum is taken in big integers
    def lcg(n, seed):
        out = np.empty(n * 2); st = seed
        for i in range(n * 2):
            st = (st * 1103 + 12345) % 65521; out[i] = (st % 2000) / 1000 - 1
        return out
    def exact_obj(a, b):
        sc = 1 << 60
        ai = np.array([int(Fraction(float(v)) * sc) for v in a], dtype=object); bi = np.array([int(Fraction(float(v)) * sc) for v in b], dtype=object)
        full = np.convolve(ai, bi); return np.array([float(Fraction(int(v), sc * sc)) for v in full])
    ek = en = es = 0.0
    for n_, m_ in ((400, 400), (700, 123), (90, 900)):
        x = lcg(n_, 5); h = lcg(m_, 7)
        v = flat(d, 8, n_, m_, 5, 7); Lk, Rk = v[0::2], v[1::2]
        for c, got in ((0, Lk), (1, Rk)):
            xx, hh = x[c::2], h[c::2]; want = exact_obj(xx, hh)
            dire = np.convolve(xx, hh); fft = ss.fftconvolve(xx, hh)
            ek = max(ek, np.max(np.abs(got[:len(want)] - want))); en = max(en, np.max(np.abs(dire - want))); es = max(es, np.max(np.abs(fft - want)))
            assert np.max(np.abs(got[:len(want)] - want)) < 1e-12 and (len(got) == len(want) or np.max(np.abs(got[len(want):])) < 1e-12)
    say(f"          53 bit inputs against the exact sum in big integers: kernel {ek:.1e}, numpy direct float64 {en:.1e}, scipy fftconvolve {es:.1e}")
    # an impulse response of four million frames (the largest accepted), one 100 frame signal
    m_ = 400000 if QUICK else 4000000; rr = np.random.default_rng(3)
    write_wav(d / "in.wav", 8000, rr.uniform(-1, 1, 100), rr.uniform(-1, 1, 100)); write_wav(d / "ir.wav", 8000, rr.uniform(-1, 1, m_) * 0.5, rr.uniform(-1, 1, m_) * 0.5)
    xi, xj = read_wav(d / "in.wav"); hi, hj = read_wav(d / "ir.wav")
    v = flat(d, 7, 1.0, 0.0, 99991); nf = int(v[0]); assert nf == 100, nf
    q = list(range(0, nf, 99991)) + list(range(nf - 4, nf)); body = v[1:-1]; err = 0.0
    for j, tt in enumerate(q):
        for c, (xx, hh) in enumerate(((xi, hi), (xj, hj))):
            lo = max(0, tt - len(hh) + 1); hi_ = min(99, tt)
            want = float(np.dot(xx[lo:hi_ + 1], hh[tt - np.arange(lo, hi_ + 1)])) / (Q * Q)
            err = max(err, abs(body[2 * j + c] - want))
    assert err < 1e-12; say(f"          an impulse response of {m_:,} frames{'' if QUICK else ' (the largest accepted)'}: {len(q)} frames checked, worst error {err:.1e}")
    # a silent signal, a silent response, a delta, a full scale square wave against a full scale response
    z = np.zeros(500); write_wav(d / "in.wav", 8000, z, z); write_wav(d / "ir.wav", 8000, np.ones(300) * 0.5, np.ones(300) * 0.5)
    assert np.all(flat(d, 1, 1.0, 10.0) == 0)
    sq = np.where(np.arange(1000) % 2 == 0, 1.0, -1.0); write_wav(d / "in.wav", 8000, sq, sq); write_wav(d / "ir.wav", 8000, sq[:700], sq[:700])
    xi, _ = read_wav(d / "in.wav"); hi, _ = read_wav(d / "ir.wav"); L, _ = pair(d, 1, 1.0, 0.0)
    assert np.max(np.abs(L - conv_ref(xi, hi, 1.0, 0)[:len(L)])) < 1e-9
    say("          silent signal, full scale square wave against a full scale square response: as exact")

# --------------------------------------------------------------------------------------------------------- modulated delay
def lag_bary(ys, mu):
    """Cubic interpolation through nodes -1, 0, 1, 2 at mu by the second barycentric form (not by Lagrange weights)."""
    xs = np.array([-1.0, 0.0, 1.0, 2.0]); wgt = np.array([-1 / 6, 1 / 2, -1 / 2, 1 / 6])
    mu = np.asarray(mu, dtype=float); out = np.zeros_like(mu)
    exact = mu == 0
    m2 = np.where(exact, 0.5, mu)                                   # the form divides by mu - node: at a node the answer is that node
    t = [wgt[j] / (m2 - xs[j]) for j in range(4)]
    num = sum(t[j] * ys[j] for j in range(4)); den = sum(t)
    return np.where(exact, ys[1], num / den)

def ref_mod(x, rate, base, depth, lfo, spread, fb, mix, tail):
    n = len(x[0]); total = n + frames(tail, rate); t = np.arange(total); fr = float(rate)
    outc = []
    for c in range(2):
        ph = 0.0 if c == 0 else spread * math.pi / 180
        inp = np.zeros(total); inp[:n] = x[c]
        Dfr = (base + depth * np.sin(2 * np.pi * lfo * t / fr + ph)) * fr / 1000
        p = t - Dfr; i0 = np.floor(p).astype(np.int64); mu = p - i0
        if fb == 0:
            def at(i): return np.where(i >= 0, inp[np.clip(i, 0, total - 1)], 0.0)
            w = lag_bary([at(i0 - 1), at(i0), at(i0 + 1), at(i0 + 2)], mu)
        else:
            dline = np.zeros(total); w = np.zeros(total)
            for k in range(total):
                i = i0[k]; ys = [dline[j] if j >= 0 else 0.0 for j in (i - 1, i, i + 1, i + 2)]
                w[k] = float(lag_bary([np.array([y]) for y in ys], np.array([mu[k]]))[0])
                dline[k] = inp[k] + fb * w[k]
        outc.append((1 - mix) * inp + mix * w)
    return outc

def check_mod(d):
    rate = 8000; rng = np.random.default_rng(5)
    # 1. the fixed line against its transfer function, for whole and fractional delays, with feedback of either sign
    worst = 0.0
    for base, fb, mix in ((12.0, 0.5, 0.7), (1.3, 0.4, 1.0), (7.77, -0.6, 0.5), (3.0, 0.0, 1.0), (2.43, 0.6, 0.8)):
        x = np.zeros(1); x[0] = 1.0; write_wav(d / "in.wav", rate, x, x)
        amp = read_wav(d / "in.wav")[0][0] / Q
        tail = 6000.0; L, R = pair(d, 2, base, 0.0, 0.0, 0.0, fb, mix, tail)
        n = len(L); w = 2 * np.pi * np.arange(n) / n; z1 = np.exp(-1j * w)
        Dfr = base * rate / 1000; ci = math.ceil(Dfr - 1e-12); mu = ci - Dfr if abs(Dfr - round(Dfr)) > 1e-9 else 0.0
        if mu == 0.0: ci = int(round(Dfr))
        wts = [-mu * (mu - 1) * (mu - 2) / 6, (mu + 1) * (mu - 1) * (mu - 2) / 2, -(mu + 1) * mu * (mu - 2) / 2, (mu + 1) * mu * (mu - 1) / 6]
        F = sum(wts[j] * z1 ** (ci - (j - 1)) for j in range(4)) if mu != 0 else z1 ** ci
        H = amp * ((1 - mix) + mix * F / (1 - fb * F))
        e = max(np.max(np.abs(np.fft.fft(L) - H)), np.max(np.abs(np.fft.fft(R) - H))); worst = max(worst, e)
        assert e < 1e-7, (base, fb, mix, e)
    say(f"modfx: the fixed line (whole and fractional delays, feedback of both signs) equals its transfer function, worst error {worst:.1e}")
    # 2. the modulated line against numpy
    cases = [(6, 2, 1.3, 90, 0.0, 0.5, 100), (2, 1.5, 0.4, 0, 0.7, 0.5, 200), (3, 2.5, 7, 180, -0.6, 1.0, 50), (12, 5, 0.25, 270, 0.2, 0.3, 20), (20, 4, 0.8, 90, 0.0, 0.5, 100)]
    worst = 0.0; means = []
    for rate_ in (8000, 16000):
        for base, depth, lfo, spread, fb, mix, tail in cases:
            n = 6000 if rate_ == 8000 else 3000
            xl = rng.uniform(-1, 1, n); xr = rng.uniform(-1, 1, n); write_wav(d / "in.wav", rate_, xl, xr)
            xi, xj = read_wav(d / "in.wav"); xq = (xi / Q, xj / Q)
            L, R = pair(d, 2, base, depth, lfo, spread, fb, mix, tail)
            rl, rr = ref_mod(xq, rate_, base, depth, lfo, spread, fb, mix, tail)
            e = max(np.max(np.abs(L - rl)), np.max(np.abs(R - rr))); worst = max(worst, e); means.append(np.mean(np.abs(L - rl)))
            assert e < 1e-11, (base, depth, lfo, e)
    say(f"modfx: {2 * len(cases)} chorus and flanger settings against numpy, worst error {worst:.1e}, mean {np.mean(means):.1e}")
    # 3. a sine against the exact sin(w (t - D(t))): the error stays under the bound of cubic interpolation, w^4 * 0.5625 / 24
    rate = 16000; base, depth, lfo = 5.0, 3.0, 1.5; worst_ratio = 0.0; rows = []
    for fr_ in (0.01, 0.03, 0.06, 0.1, 0.2, 0.3):
        hz = fr_ * rate; n = 8000
        L, _ = pair(d, 6, hz, n, rate, base, depth, lfo, 0.0, 0.0, 1.0, 0.0)
        t = np.arange(n); Dfr = (base + depth * np.sin(2 * np.pi * lfo * t / rate)) * rate / 1000
        want = np.sin(2 * np.pi * hz * (t - Dfr) / rate); want[t - Dfr < 0] = 0       # before the line is full the output is silence, not a sine
        valid = (t - Dfr) >= 1
        e = np.max(np.abs(L[:n][valid] - want[valid])); w = 2 * np.pi * fr_; bound = w ** 4 * 0.5625 / 24 * 1.0000001 + 1e-15
        rows.append((fr_, e, bound)); assert e <= bound, (fr_, e, bound); worst_ratio = max(worst_ratio, e / bound)
    say("modfx: a modulated sine against sin(w (t - D(t))), error / bound of cubic Lagrange: " + ", ".join(f"f/fs {f}: {e:.1e}/{b:.1e}" for f, e, b in rows))
    # 4. Doppler: the pitch of the wet signal swings by depth * 2 pi * lfo / 1000 of its frequency
    rate = 16000; hz = 1000.0; n = 32000; base, depth, lfo = 6.0, 3.0, 2.0
    L, _ = pair(d, 6, hz, n, rate, base, depth, lfo, 0.0, 0.0, 1.0, 0.0)
    ph = np.unwrap(np.angle(ss.hilbert(L[:n]))); inst = np.diff(ph) * rate / (2 * np.pi) / hz
    sel = slice(2000, n - 2000); swing = (inst[sel].max() - inst[sel].min()) / 2; want = depth * 2 * math.pi * lfo / 1000
    assert abs(swing - want) / want < 0.01, (swing, want)
    say(f"modfx: pitch swing of a 1 kHz tone through a {depth} ms, {lfo} Hz sweep: measured {swing:.5f}, written {want:.5f} of the frequency")

# ------------------------------------------------------------------------------------------------------------------ rooms
def np_images(L, a, s, m, rmax):
    ax = []
    for k in range(3):
        b0 = math.sqrt(1 - a[2 * k]); b1 = math.sqrt(1 - a[2 * k + 1]); nmax = int(rmax // (2 * L[k])) + 2
        n = np.arange(-nmax, nmax + 1); dd = []; cc = []
        for q in (0, 1):
            pos = (1 - 2 * q) * s[k] + 2 * n * L[k]; dist = np.abs(pos - m[k]); coef = b0 ** np.abs(n - q) * b1 ** np.abs(n)
            keep = dist <= rmax; dd.append(dist[keep]); cc.append(coef[keep])
        ax.append((np.concatenate(dd), np.concatenate(cc)))
    (dx, cx), (dy, cy), (dz, cz) = ax
    D2 = dx[:, None, None] ** 2 + dy[None, :, None] ** 2 + dz[None, None, :] ** 2
    A = cx[:, None, None] * cy[None, :, None] * cz[None, None, :]
    keep = D2 <= rmax ** 2; dist = np.sqrt(D2[keep]); amp = A[keep] / (4 * math.pi * dist)
    return dist, amp

def mirror_images(L, a, s, m, rmax):
    """The images by mirroring: reflect the source in the six wall planes, one wall at a time, counting the walls it met."""
    seen = {tuple(round(v, 7) for v in s): (0,) * 6}; cur = [(tuple(s), (0,) * 6)]
    while cur:
        nxt = []
        for pos, cnt in cur:
            for axis in range(3):
                for side in (0, 1):
                    p = list(pos); p[axis] = (0.0 if side == 0 else L[axis]) * 2 - p[axis]
                    # keep only images that can still be within range of the microphone
                    if math.dist(p, m) > rmax + 2 * max(L): continue
                    key = tuple(round(v, 7) for v in p)
                    if key in seen: continue
                    c = list(cnt); c[2 * axis + side] += 1; seen[key] = tuple(c); nxt.append((tuple(p), tuple(c)))
        cur = nxt
    dist = []; amp = []
    for key, cnt in seen.items():
        dd = math.dist(key, m)
        if dd > rmax: continue
        b = 1.0
        for w in range(6): b *= math.sqrt(1 - a[w]) ** cnt[w]
        dist.append(dd); amp.append(b / (4 * math.pi * dd))
    return np.array(dist), np.array(amp)

def render(dist, amp, rate, n):
    out = np.zeros(n); tau = dist * rate / C; f = np.floor(tau).astype(int)
    for off in range(-3, 5):
        s = f + off; t = s - tau
        h = np.where(np.abs(t) > 1e-12, np.sinc(t), 1.0) * 0.5 * (1 + np.cos(np.pi * t / 4)); ok = (s >= 0) & (s < n)
        np.add.at(out, s[ok], (amp * h)[ok])
    return out

def schroeder(ir, rate):
    e = np.cumsum((ir ** 2)[::-1])[::-1]; return 10 * np.log10(np.maximum(e, 1e-300) / e[0])

def rt(ir, rate, hi, lo):
    db = schroeder(ir, rate); t = np.arange(len(ir)) / rate; m = (db <= hi) & (db >= lo)
    return -60 / np.polyfit(t[m], db[m], 1)[0]

def sabine(L, a):
    V = L[0] * L[1] * L[2]; A = L[1] * L[2] * (a[0] + a[1]) + L[0] * L[2] * (a[2] + a[3]) + L[0] * L[1] * (a[4] + a[5])
    return 24 * math.log(10) * V / (C * A)

def eyring(L, a):
    V = L[0] * L[1] * L[2]; S = 2 * (L[0] * L[1] + L[1] * L[2] + L[0] * L[2])
    A = L[1] * L[2] * (a[0] + a[1]) + L[0] * L[2] * (a[2] + a[3]) + L[0] * L[1] * (a[4] + a[5])
    return 24 * math.log(10) * V / (-C * S * math.log(1 - A / S))

def lattice_decay(L, a, tg, nq=200):
    """Energy arriving per unit time, averaged over all directions of an octant: a ray of length ct meets |u_i| ct / L_i walls
    of axis i, half at each side. No image is enumerated: this is the continuous limit of the lattice."""
    th = (np.arange(nq) + 0.5) * (math.pi / 2) / nq
    TH, PH = np.meshgrid(th, th, indexing="ij"); u = [np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)]
    w = np.sin(TH); w = w / w.sum()
    lam = sum(u[i] / (2 * L[i]) * (math.log(1 - a[2 * i]) + math.log(1 - a[2 * i + 1])) for i in range(3))
    return np.array([np.sum(w * np.exp(C * t * lam)) for t in tg])

def lattice_rt(L, a, hi, lo):
    tg = np.linspace(0, 4 * sabine(L, a) * 1.5, 1201); P = lattice_decay(L, a, tg); dt = tg[1] - tg[0]
    E = np.append(np.cumsum(((P[:-1] + P[1:]) / 2 * dt)[::-1])[::-1], 0); db = 10 * np.log10(np.maximum(E, 1e-300) / E[0])
    m = (db <= hi) & (db >= lo); return -60 / np.polyfit(tg[m], db[m], 1)[0]

ROOMS = [  # name, dims, absorption [x0 x1 y0 y1 z0 z1], source, microphone, seconds
    ("cube 4 m, a = 0.3", [4, 4, 4], [.3] * 6, [1.2, 1.5, 1.0], [2.8, 2.5, 2.6], 0.6),
    ("4 x 3 x 2.5 m, a = 0.4", [4, 3, 2.5], [.4] * 6, [1.0, 0.8, 1.2], [3.0, 2.2, 1.5], 0.4),
    ("6 x 5 x 3 m, a = 0.2", [6, 5, 3], [.2] * 6, [2.0, 1.5, 1.2], [4.0, 3.5, 1.6], 0.9),
    ("5 x 4 x 3 m, floor 0.7, ceiling 0.05", [5, 4, 3], [.2, .2, .2, .2, .7, .05], [1.5, 1.2, 1.3], [3.5, 2.8, 1.6], 0.9),
]

def check_rooms(d):
    rate = 8000
    # the closed formula, the mirrors, and the NEX library agree
    L = [6, 5, 3]; a = [.1, .3, .2, .4, .6, .05]; s = [2, 1.5, 1.2]; m = [4, 3.5, 1.6]
    dist, amp = np_images(L, a, s, m, 22.0); md, ma = mirror_images(L, a, s, m, 22.0)
    assert len(dist) == len(md), (len(dist), len(md))
    assert abs(np.sum(amp ** 2) - np.sum(ma ** 2)) < 1e-12 * np.sum(amp ** 2)
    assert np.allclose(np.sort(dist), np.sort(md), atol=1e-9) and np.allclose(np.sort(np.abs(amp)), np.sort(np.abs(ma)), rtol=1e-9, atol=0)
    say(f"rooms: the closed formula and a mirror-by-mirror construction find the same {len(dist)} images (distances and amplitudes)")
    args = [*L, *a, *s, *m]
    v = flat(d, 4, *args, 22.0); nd = v[0::2]; na = v[1::2]
    assert len(nd) == len(dist) and np.allclose(np.sort(nd), np.sort(dist), atol=1e-9) and np.allclose(np.sort(na), np.sort(amp), rtol=1e-9)
    n = int(0.06 * rate); ir = flat(d, 3, *args, rate, 0.06)
    ref = render(*np_images(L, a, s, m, C * (n + 8) / rate), rate, n)
    e = np.max(np.abs(ir - ref)); assert len(ir) == n and e < 1e-12 * np.max(np.abs(ref)), e
    say(f"rooms: lib/space.nex against numpy: {len(dist)} images and a {n} sample response, worst difference {e:.1e} of a peak {np.max(np.abs(ref)):.3f}")
    # the same laws in numpy: 1/r, and the number of images against the ball
    cnt = len(np_images([6, 5, 3], [.2] * 6, [2, 1.5, 1.2], [4, 3.5, 1.6], 120.0)[0]); ball = 4 * math.pi * 120 ** 3 / 3 / 90
    assert abs(cnt - ball) < 0.01 * ball
    say(f"rooms: images within 120 m of a 90 m^3 room: {cnt}, the ball volume over the room volume: {ball:.0f}")
    # reverberation times: NEX on two rooms (the sheet does the rest), numpy on all, against Sabine, Eyring and the lattice
    say("rooms: reverberation time from the response (T20: -5..-25 dB, T30: -5..-35, late: -25..-55), in seconds, against the formulas")
    say("        room                                      T20    T30   late | Sabine Eyring lattice(late) | late/Eyring late/Sabine late/lattice")
    for k, (name, L, a, s, m, dur) in enumerate(ROOMS):
        nn = int(dur * rate); dist, amp = np_images(L, a, s, m, C * (nn + 8) / rate); ir = render(dist, amp, rate, nn)
        if k == 0 or (k == 1 and not QUICK):
            args = [*L, *a, *s, *m]; ir2 = flat(d, 3, *args, rate, dur); e = np.max(np.abs(ir2 - ir)); assert e < 1e-12 * np.max(np.abs(ir)), (name, e)
        t20, t30, late = rt(ir, rate, -5, -25), rt(ir, rate, -5, -35), rt(ir, rate, -25, -55)
        sab, eyr, lat = sabine(L, a), eyring(L, a), lattice_rt(L, a, -25, -55)
        assert eyr < sab
        assert abs(late - lat) / lat < 0.15, (name, late, lat)
        say(f"        {name:<40} {t20:6.3f} {t30:6.3f} {late:6.3f} | {sab:6.3f} {eyr:6.3f} {lat:6.3f}       | {late / eyr:6.2f} {late / sab:6.2f} {late / lat:6.2f}")
    say("        NEX computed the responses of the first two rooms; the late decay is within 15 percent of the lattice quadrature in all four")

# ------------------------------------------------------------------------------------------------------------------ refusals
def check_refusals(d):
    rate = 8000; x = np.linspace(-0.5, 0.5, 100); write_wav(d / "in.wav", rate, x, x)
    modes = [m for m in range(10, 51) if m != 27] + list(range(51, 58)) + [58, 59, 60, 61, 62, 63]
    for mode in modes:
        r = run(d, mode)
        assert r.returncode != 0 and r.stderr.strip(), f"mode {mode} was not refused (rc {r.returncode}, stdout {r.stdout[:80]!r})"
        # refused by the kernel's own message, not by a crash (an out of range index or a division by zero also stops the program)
        assert any(w in r.stderr for w in ("invalid", "too long", "empty impulse", "nonfinite", "sidechain length", "room:", "images:", "rt60", "edc:", "eyring:", "sabine:", "impulse response:")), f"mode {mode} stopped without a message of its own: {r.stderr.strip()[:120]!r}"
    say(f"refusals: {len(modes)} bad calls (parameters out of range, empty or odd arrays, NaN and infinity in the signal, response and sidechain, rates outside 8000..192000, sizes over the limits) stopped with the kernel's own message; no call can reach the 20,000,000 frame output limit, arrays stop at 16,000,000 numbers")

# ---------------------------------------------------------------------------------------------------------------- bench
def bench(d):
    # one timing of each case, taken inside NEX around the kernel alone, never repeated and never compared with any other tool
    rows = []
    for rate, n_s, m_s in ((48000, 10.0, 2.0), (48000, 60.0, 0.5), (48000, 2.0, 60.0), (44100, 5.0, 4.0)):
        n_, m_ = int(rate * n_s), int(rate * m_s); rr = np.random.default_rng(1)
        write_wav(d / "in.wav", rate, rr.uniform(-1, 1, n_), rr.uniform(-1, 1, n_)); write_wav(d / "ir.wav", rate, decaying_ir(m_, rate, 1, 1.0), decaying_ir(m_, rate, 2, 1.0))
        v = flat(d, 7, 1.0, 0.0, 100000); rows.append((rate, n_s, m_s, v[-1]))
    for rate, n_s, m_s, sec in rows:
        say(f"bench: {n_s:g} s of stereo audio at {rate} Hz through a {m_s:g} s response: {sec:.2f} s ({n_s / sec:.0f} s of audio per second)")

def main():
    d = Path(tempfile.mkdtemp(prefix="space2_"))
    try:
        import time
        for f in (check_gate, check_conv, check_mod, check_rooms, check_refusals):
            t0 = time.time(); f(d)
            if "--times" in sys.argv: print(f"  [{f.__name__}: {time.time() - t0:.1f} s]")
        if "--bench" in sys.argv: bench(d)
        print("space2 check: all pass")
    finally:
        shutil.rmtree(d, ignore_errors=True)

if __name__ == "__main__":
    main()
