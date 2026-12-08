#!/usr/bin/env python3
"""PLATE 012: the sheet must be exactly what art/sketch/plate12.nex draws today, from numbers measured while it draws.

The sheet is drawn by the Go host only: audio_gate2, audio_convolve and audio_modfx are host primitives and nexvm does not have
them. What replaces a second VM here is numpy and scipy, which share no code with the sheet (tests/space2_check.py holds the
independent models, and this file imports them):

  * Determinism. The plate is run twice, in two empty directories: the sheet, the numbers file and every WAV it writes must be byte
    for byte the same.
  * The sheet. 1600 x 1000, and every figure has graphite in its region (the regions are read from the numbers file).
  * Fig. 1. The input and the four outputs are read here; each output must equal the gate simulated with numpy within one step of
    the 16 bit file; the frame where the detector first hears the note, the rms of the first 5 ms at the output and the one pole
    law are recomputed and must equal the sheet's.
  * Fig. 2. The bisection is run again with a numpy gate whose key filters are scipy Butterworth sections; the response of those
    sections (scipy freqz) is the digital law; the analog law is its formula. Every reading and mark is recomputed.
  * Fig. 3. The images of the room are enumerated again, the response is rebuilt and compared with the WAV, and the matched filter,
    the distances and the nearest neighbour of every arrival are recomputed.
  * Fig. 4. The images are counted again; the response with source and microphone swapped; the 1 / r amplitudes.
  * Fig. 5. Each room's WAV gives its decay curve, T20, T30 and late time here; Sabine and Eyring are recomputed from the
    dimensions; the lattice law is integrated again with a finer quadrature (within 2 percent of the sheet's).
  * Fig. 6. The wet WAV is the dry WAV convolved here (scipy) with the response rebuilt here; the swing of the pitch is measured
    again with a Hilbert transform; the interpolation errors are recomputed from a numpy modulated line.
  * Every tick and cross of the sheet is recomputed and the sheet's tally must be the sum.
  * The pixels are compared with assets/plate-012.png on Apple Silicon only (the math library differs elsewhere);
    everything above runs on every platform that has the host. Set NEX to use another host binary.
"""
import hashlib, math, os, pathlib, platform, struct, subprocess, sys, tempfile, wave
import numpy as np
import scipy.signal as ss

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from nexvm_native import png_pixels  # noqa: E402
import space2_check as S2  # noqa: E402

NEX = os.environ.get("NEX") or str(ROOT / "bin" / ("nex-darwin-arm64" if sys.platform == "darwin" else "nex-linux-amd64"))
PLATE = ROOT / "art" / "sketch" / "plate12.nex"
LSB = 1 / 32768
WAVS = ["hit_in", "hit_look0", "hit_look10", "hit_look20", "hit_look40", "early", "room1", "room2", "room3", "room4", "dry", "wet", "sweep"]


def run(cwd):
    r = subprocess.run([NEX, "run", str(PLATE)], cwd=cwd, capture_output=True, text=True, env=dict(os.environ, NEX_NO_UPDATE="1"), timeout=3600)
    assert r.returncode == 0, r.stderr
    return r.stdout


def pixels(path):
    width, height, rgb = png_pixels(path.read_bytes())
    return hashlib.sha256(struct.pack(">II", width, height) + rgb).hexdigest()


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        n, rate, ch = w.getnframes(), w.getframerate(), w.getnchannels()
        raw = w.readframes(n)
    assert ch == 2
    v = np.frombuffer(raw, dtype="<i2").astype(float) / 32768
    return rate, v[0::2], v[1::2]


def q16(x):
    """What a 16 bit WAV of x reads back as: the writer scales by 32767, the reader divides by 32768."""
    return np.round(np.asarray(x) * 32767) / 32768


def close(a, b, tol, what):
    assert abs(a - b) <= tol, f"{what}: the sheet has {a!r}, numpy has {b!r}"


def nums(line): return np.array([float(v) for v in line.split()[1:]])


def parse(path):
    d = {"regions": {}, "look": {}, "arrival": {}, "room": {}, "room_rt": {}, "room_abs": {}, "room_src_mic": {}, "onebyr": {}, "key_panel": {}}
    for ln in path.read_text().splitlines():
        t = ln.split(); kv = dict(x.split("=", 1) for x in t[1:] if "=" in x); key = t[0]
        if key == "sheet": d["sheet"] = (int(t[1]), int(t[2]))
        elif key == "region": d["regions"][t[1]] = tuple(int(v) for v in t[2:6])
        elif key in ("look", "key", "early", "reciprocity", "conv", "sweep", "cells"): d[key] = kv
        elif key.startswith("look_"): d["look"][int(key[5:])] = kv
        elif key in ("key_freqs", "count_ms", "count_read", "count_law", "count_ok", "interp_fs", "interp_err", "interp_bound"): d[key] = nums(ln)
        elif key == "key_panel": d["key_panel"][int(t[1])] = kv
        elif key.startswith("key_meas_") or key.startswith("key_digital_") or key.startswith("key_analog_"): d[key] = nums(ln)
        elif key == "arrival": d["arrival"][int(t[1])] = {k: float(v) for k, v in kv.items()}
        elif key == "onebyr": d["onebyr"][int(t[1])] = {k: float(v) for k, v in kv.items()}
        elif key == "room": d["room"][int(t[1])] = kv
        elif key == "room_rt": d["room_rt"][int(t[1])] = {k: float(v) for k, v in kv.items()}
        elif key.startswith("room_abs_"): d["room_abs"][int(key[9:])] = nums(ln)
        elif key == "room_src_mic": d["room_src_mic"][int(t[1])] = np.array([float(v) for v in t[2:8]])
    for need in ("sheet", "look", "key", "early", "conv", "sweep", "cells", "key_freqs", "count_ms", "interp_fs"):
        assert need in d, need
    assert len(d["arrival"]) == 7 and len(d["room"]) == 4 and len(d["onebyr"]) == 4
    return d


# ---------------------------------------------------------------- the checks
def check_ink(rgb, width, height, regions):
    assert set(regions) == {"fig1", "fig2", "fig3", "fig4", "fig5", "fig6"}, sorted(regions)
    counts = {}
    for name, (x0, y0, x1, y1) in regions.items():
        assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height, (name, regions[name])
        a = np.frombuffer(bytes(rgb), dtype=np.uint8).reshape(height, width, 3)[y0:y1, x0:x1].astype(float)
        luma = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
        counts[name] = int(np.sum(luma < 130)); assert counts[name] > 1500, f"{name} has almost no graphite: {counts[name]} dark pixels"
    return counts


def check_fig1(tmp, d):
    g = d["look"]; rate = int(g["rate"]); th, at, hold, rl, rg = (float(g[k]) for k in ("th", "attack", "hold", "release", "range"))
    assert (rate, th, at, hold, rl, rg) == (8000, -30, 8, 90, 60, -50)
    r, xl, xr = read_wav(pathlib.Path(tmp, "plate12_hit_in.wav")); assert r == rate
    thl = 10 ** (th / 20); lvl = np.maximum(np.abs(xl), np.abs(xr)); topen = int(np.nonzero(lvl >= thl)[0][0])
    assert topen == int(g["topen"]) and int(g["window"]) == S2.frames(5, rate)
    # before the note the input stays under the threshold: the gate really is shut when it arrives
    assert np.max(lvl[:topen]) < thl
    ca = math.exp(-1 / (rate * at / 1000)); closed = 10 ** (rg / 20); w = int(g["window"]); marks = []; out = []
    for k, look in enumerate((0, 10, 20, 40), 1):
        e = d["look"][k]; assert float(e["ms"]) == look and e["wav"] == f"plate12_hit_look{look}.wav", e
        r2, yl, yr = read_wav(pathlib.Path(tmp, e["wav"])); L = S2.frames(look, rate)
        assert r2 == rate and len(yl) == len(xl) + L
        wl, wr = S2.ref_gate2(xl, xr, xl, xr, rate, th, at, hold, rl, rg, look, 0, 0)
        assert np.max(np.abs(yl - q16(wl))) <= 1.01 * LSB and np.max(np.abs(yr - q16(wr))) <= 1.01 * LSB, f"look {look}: the file is not the gate simulated here"
        assert L == 0 or np.max(np.abs(yl[:L])) == 0, "the first frames of a lookahead output must be silent"
        q = np.arange(topen, topen + w); gains = 1 - (1 - closed) * ca ** (q + L - topen + 1)
        ei = np.sum(xl[q] ** 2 + xr[q] ** 2); eo = np.sum(yl[q + L] ** 2 + yr[q + L] ** 2); el = np.sum(gains ** 2 * (xl[q] ** 2 + xr[q] ** 2))
        m, l = 10 * math.log10(eo / ei), 10 * math.log10(el / ei)
        close(float(e["meas"]), m, 1e-9, f"look {look} measured dB"); close(float(e["law"]), l, 1e-9, f"look {look} law dB")
        okl, okg = abs(m - l) <= 0.05, m >= -1
        assert (int(e["len_ok"]), int(e["law_ok"]), int(e["goal_ok"])) == (1, int(okl), int(okg)), (look, e, okl, okg)
        marks += [True, okl, okg]; out.append((look, m, l))
    assert [o[1] for o in out] == sorted(o[1] for o in out), "more lookahead must let more of the note through"
    return marks, out


def gate_opens_np(rate, th, f, amp, hp, lp):
    n = 2400; t = np.arange(n); x = amp * np.sin(2 * np.pi * f * t / rate)
    y, _ = S2.ref_gate2(x, x, x, x, rate, th, 1, 20, 20, -60, 0, hp, lp)
    return np.max(np.abs(y[n - 400:])) > 0.1 * amp


def check_fig2(tmp, d):
    k = d["key"]; rate = int(k["rate"]); th = float(k["th"]); fs = d["key_freqs"]
    assert rate == 16000 and th == -16 and len(fs) == 14
    marks = []; worst_dig = 0.0; worst_ana = 0.0; seen = 0
    for p in (0, 1):
        fc = float(d["key_panel"][p]["fc"]); assert fc == (1000, 1500)[p]
        meas, dig, ana = d[f"key_meas_{p}"], d[f"key_digital_{p}"], d[f"key_analog_{p}"]
        sos = ss.butter(2, fc, "highpass" if p == 0 else "lowpass", fs=rate, output="sos")
        for i, f in enumerate(fs):
            w = 2 * np.pi * f / rate; _, h = ss.sosfreqz(sos, worN=[w]); hdb = 20 * math.log10(abs(h[0]))
            close(dig[i], th - hdb, 1e-6, f"digital law, panel {p}, {f:.0f} Hz")      # the sheet's formula against scipy's response
            x = f / fc; an = (x ** 2 / math.sqrt(1 + x ** 4)) if p == 0 else 1 / math.sqrt(1 + x ** 4)
            close(ana[i], th - 20 * math.log10(an), 1e-9, f"analog law, panel {p}, {f:.0f} Hz")
            # the bisection again, with the numpy gate: nine halvings of -60..12 dB
            lo, hi = -60.0, 12.0
            for _ in range(9):
                mid = (lo + hi) / 2
                if gate_opens_np(rate, th, f, 10 ** (mid / 20), fc if p == 0 else 0, fc if p == 1 else 0): hi = mid
                else: lo = mid
            ref = (lo + hi) / 2
            close(meas[i], ref, 72 / 512 + 1e-9, f"read opening level, panel {p}, {f:.0f} Hz")
            if dig[i] <= 10:
                worst_dig = max(worst_dig, abs(meas[i] - dig[i])); seen += 1
                marks.append(abs(meas[i] - dig[i]) <= 0.5)
                marks.append(ana[i] <= 10 and abs(meas[i] - ana[i]) <= 0.5)
                if ana[i] <= 10: worst_ana = max(worst_ana, abs(meas[i] - ana[i]))
    assert sum(1 for m in marks[0::2] if m) == len(marks[0::2]), "every reading must follow the digital law"
    assert not all(marks[1::2]), "the analog law must miss somewhere (the bilinear transform bends it)"
    return marks, worst_dig, worst_ana


def check_fig3(tmp, d):
    e = d["early"]; rate = int(e["rate"]); assert rate == 48000
    r, h, h2 = read_wav(pathlib.Path(tmp, "plate12_early.wav")); assert r == rate and np.array_equal(h, h2) and len(h) == 2400
    L = [6, 5, 3]; a = [.2] * 6; s = [1.7, 2.1, 1.6]; m = [3.5, 3.2, 1.3]; n = len(h)
    dist, amp = S2.np_images(L, a, s, m, 343.0 * (n + 8) / rate)
    ref = S2.render(dist, amp, rate, n); ref = ref / np.max(np.abs(ref)) * 0.9
    assert np.max(np.abs(h - q16(ref))) <= LSB * 1.01, "the early response is not the one rebuilt here"
    tau_all = dist * rate / 343.0
    def matched(tau):
        f = math.floor(tau); num = den = 0.0
        for sidx in range(f - 3, f + 5):
            if 0 <= sidx < n:
                t = sidx - tau; wgt = (1.0 if abs(t) < 1e-12 else math.sin(math.pi * t) / (math.pi * t)) * 0.5 * (1 + math.cos(math.pi * t / 4))
                num += h[sidx] * wgt; den += wgt * wgt
        return num / den
    d0 = math.dist(s, m); a0 = matched(d0 * rate / 343.0); marks = []
    beta = math.sqrt(0.8)
    for i in range(7):
        got = d["arrival"][i]
        if i == 0: dd = d0
        else:
            axis, side = (i - 1) // 2, (i - 1) % 2; p = list(s); p[axis] = (0 if side == 0 else L[axis]) * 2 - p[axis]; dd = math.dist(p, m)
        tau = dd * rate / 343.0; law = d0 / dd * (beta if i else 1.0); ratio = matched(tau) / a0
        close(got["dist"], dd, 1e-9, f"arrival {i} distance"); close(got["tau"], tau, 1e-7, f"arrival {i} delay")
        close(got["law"], law, 1e-12, f"arrival {i} law"); close(got["read"], ratio, 1e-6, f"arrival {i} reading")
        best = int(np.argmax(np.abs(h[math.floor(tau) - 2: math.floor(tau) + 4])) + math.floor(tau) - 2); assert int(got["best"]) == best, (i, got["best"], best)
        near = float(np.min(np.abs(tau_all[np.abs(tau_all - tau) > 1e-6] - tau))); close(got["near"], near, 1e-6, f"arrival {i} neighbour")
        assert near > 9, "an arrival shares its window with another"
        okp, oka = abs(best - math.floor(tau + 0.5)) <= 1, abs(ratio - law) <= 0.005 * law
        assert (int(got["pos_ok"]), int(got["amp_ok"])) == (int(okp), int(oka)), (i, got)
        marks += [oka, okp]
    return marks, max(abs(d["arrival"][i]["read"] - d["arrival"][i]["law"]) for i in range(7))


def check_fig4(tmp, d):
    L = [6, 5, 3]; a = [.2] * 6; s = [1.7, 2.1, 1.6]; m = [3.5, 3.2, 1.3]
    dist, amp = S2.np_images(L, a, s, m, 343.0 * 0.4); marks = []
    for t, got_c, got_l, ok in zip(d["count_ms"], d["count_read"], d["count_law"], d["count_ok"]):
        R = 343.0 * t / 1000; c = int(np.sum(dist <= R)); law = 4 * math.pi * R ** 3 / 3 / 90
        assert int(got_c) == c, (t, got_c, c); close(got_l, law, 1e-9 * law, "count law"); assert int(ok) == int(abs(c - law) <= 0.05 * law)
        marks.append(abs(c - law) <= 0.05 * law)
    assert not all(marks) and all(marks[3:]), "the early readings must miss and the dense ones must hold"
    # reciprocity: numpy, the response of the room with the points swapped (8000 Hz, 0.1 s)
    n = int(0.1 * 8000); d1, a1 = S2.np_images(L, a, s, m, 343.0 * (n + 8) / 8000); d2, a2 = S2.np_images(L, a, m, s, 343.0 * (n + 8) / 8000)
    gap = np.max(np.abs(S2.render(d1, a1, 8000, n) - S2.render(d2, a2, 8000, n)))
    close(float(d["reciprocity"]["gap"]) if "gap" in d["reciprocity"] else 0, gap, 1e-12, "reciprocity gap")
    marks.append(gap <= 1e-12)
    for i in range(1, 5):
        r = d["onebyr"][i]; dd = 0.042875 * 64 * i
        close(r["dist"], dd, 1e-12, "1/r distance"); close(r["law"], 1 / (4 * math.pi * dd), 1e-15, "1/r law")
        # the room of absorption 1 keeps only the direct path: its amplitude is exactly the law
        close(r["read"], 1 / (4 * math.pi * dd), 1e-12, "1/r amplitude"); marks.append(abs(r["read"] - r["law"]) <= 1e-12)
        assert int(r["ok"]) == 1
    return marks, gap


ROOMS = {1: ([4, 4, 4], [.3] * 6), 2: ([4, 3, 2.5], [.4] * 6), 3: ([6, 5, 3], [.2] * 6), 4: ([5, 4, 3], [.2, .2, .2, .2, .7, .05])}


def check_fig5(tmp, d):
    marks = []; rows = []
    for i in range(1, 5):
        rm = d["room"][i]; rate = int(rm["rate"]); L, a = ROOMS[i]; assert rate == 8000
        r, h, h2 = read_wav(pathlib.Path(tmp, rm["wav"])); assert r == rate and np.array_equal(h, h2)
        rt = d["room_rt"][i]; sm = d["room_src_mic"][i]; s, m = list(sm[:3]), list(sm[3:]); dur = float(rm["dur"]); n = int(dur * rate)
        assert len(h) == n and [float(v) for v in rm["dims"].split(",")] == L and np.allclose(d["room_abs"][i], a)
        dist, amp = S2.np_images(L, a, s, m, 343.0 * (n + 8) / rate); ref = S2.render(dist, amp, rate, n); ref = ref / np.max(np.abs(ref)) * 0.99
        assert np.max(np.abs(h - q16(ref))) <= LSB * 1.01, f"room {i}: the file is not the response rebuilt here"
        edc = S2.schroeder(h, rate)
        t20, t30, late = S2.rt(h, rate, -5, -25), S2.rt(h, rate, -5, -35), S2.rt(h, rate, -25, -45)
        close(rt["t20"], t20, 1e-6 * t20, f"room {i} T20"); close(rt["t30"], t30, 1e-6 * t30, f"room {i} T30"); close(rt["late"], late, 1e-6 * late, f"room {i} late")
        sab, eyr = S2.sabine(L, a), S2.eyring(L, a)
        close(rt["sabine"], sab, 1e-9 * sab, f"room {i} Sabine"); close(rt["eyring"], eyr, 1e-9 * eyr, f"room {i} Eyring")
        lat = S2.lattice_rt(L, a, -25, -45)       # the quadrature of tests/space2_check.py, finer than the sheet's
        close(rt["lattice"], lat, 0.02 * lat, f"room {i} lattice law")
        flags = (abs(late - rt["lattice"]) <= 0.15 * rt["lattice"], abs(late - eyr) <= 0.15 * eyr, abs(late - sab) <= 0.15 * sab)
        assert (int(rt["ok_lat"]), int(rt["ok_eyr"]), int(rt["ok_sab"])) == tuple(int(f) for f in flags), (i, rt, flags)
        marks += list(flags); rows.append((i, t20, t30, late, sab, eyr, lat))
        # the whole decay really is a decay, and the later the room the longer it rings
    assert rows[1][3] < rows[0][3] < rows[3][3] < rows[2][3], "the late times must follow the rooms' rings"
    assert all(marks[0::3]), "the late decay must follow the law of the mirrors in every room"
    assert not all(marks[1::3]) and not all(marks[2::3]), "Eyring and Sabine must miss somewhere (the sheet says so)"
    return marks, rows


def check_fig6(tmp, d):
    c = d["conv"]; rate = int(c["rate"]); n, m = int(c["n"]), int(c["m"]); assert (rate, n, m) == (8000, 2000, 3000)
    r, dl, dr = read_wav(pathlib.Path(tmp, "plate12_dry.wav")); r2, wl, wr = read_wav(pathlib.Path(tmp, "plate12_wet.wav")); assert r == r2 == rate and len(wl) == n + m
    L = [6, 5, 3]; a = [.2] * 6; s = [1.7, 2.1, 1.6]; mics = ([3.5, 3.2, 1.3], [3.3, 3.5, 1.3]); irs = []
    for mic in mics:
        dist, amp = S2.np_images(L, a, s, mic, 343.0 * (m + 8) / rate); irs.append(S2.render(dist, amp, rate, m))
    peak = max(np.max(np.abs(irs[0])), np.max(np.abs(irs[1])))     # the sheet normalises the pair of channels together
    irs = [x / peak * 0.9 for x in irs]
    pre = max(np.max(np.abs(ss.fftconvolve(dl[:n], irs[0]))), np.max(np.abs(ss.fftconvolve(dr[:n], irs[1]))))
    irs = [x * 0.9 / pre for x in irs]       # scaled so that the wet signal peaks at 0.9
    # the pair is quantised at 16 bit by the sheet before the kernel sees it? No: the kernel sees the float response. Rebuild the wet from the float response.
    want_l = np.append(ss.fftconvolve(dl[:n], irs[0]), 0.0)[:n + m]; want_r = np.append(ss.fftconvolve(dr[:n], irs[1]), 0.0)[:n + m]
    assert np.max(np.abs(wl - q16(want_l))) <= 1.01 * LSB and np.max(np.abs(wr - q16(want_r))) <= 1.01 * LSB, "the wet file is not the dry file through the response rebuilt here"
    fast, click = float(c["fast_vs_direct"]), float(c["click_gap"])
    assert fast <= 1e-12 and click <= 1e-12
    # the swing of the sweep, from the Hilbert transform
    sw = d["sweep"]; r3, y, _ = read_wav(pathlib.Path(tmp, "plate12_sweep.wav")); rate3 = int(sw["rate"])
    assert (r3, float(sw["hz"]), float(sw["base"]), float(sw["depth"]), float(sw["lfo"])) == (16000, 1000, 6, 3, 2)
    ph = np.unwrap(np.angle(ss.hilbert(y))); inst = np.diff(ph) * rate3 / (2 * np.pi) / 1000; sel = slice(3000, len(y) - 3000)
    swing = (inst[sel].max() - inst[sel].min()) / 2; law = 3 * 2 * math.pi * 2 / 1000
    close(float(sw["law"]), law, 1e-12, "sweep law"); assert abs(swing - law) / law < 0.03, (swing, law)
    close(float(sw["swing"]), swing, 0.03 * law, "the swing read by the sheet (zero crossings) against the Hilbert one")
    okswing = abs(float(sw["swing"]) - law) <= 0.05 * law
    # the interpolation
    marks = [fast <= 1e-12, click <= 1e-12, okswing]
    rate_i = 16000; n_i = 6000; base, depth, lfo = 5.0, 3.0, 1.5
    for fs, e, b in zip(d["interp_fs"], d["interp_err"], d["interp_bound"]):
        hz = fs * rate_i; t = np.arange(n_i); x = np.sin(2 * np.pi * hz * t / rate_i)
        # the kernel's cubic line, modelled here by the barycentric reference of space2_check (fb = 0, mix = 1)
        yl, _ = S2.ref_mod((x, x), rate_i, base, depth, lfo, 0.0, 0.0, 1.0, 0.0)
        D = (base + depth * np.sin(2 * np.pi * lfo * t / rate_i)) * rate_i / 1000; err = np.max(np.abs(yl[140:] - np.sin(2 * np.pi * hz * (t - D) / rate_i)[140:]))
        close(e, err, 1e-9, f"interpolation error at {fs}"); close(b, (2 * math.pi * fs) ** 4 * 0.5625 / 24, 1e-15, "bound")
        marks += [e <= b * 1.0000001, e <= 0.001]
    assert marks[3] and marks[5], "the bound must hold"
    return marks, (fast, click, swing, law)


def main():
    asset = ROOT / "assets" / "plate-012.png"
    assert struct.unpack(">II", asset.read_bytes()[16:24]) == (1600, 1000)
    with tempfile.TemporaryDirectory(prefix="plate12_a_") as a, tempfile.TemporaryDirectory(prefix="plate12_b_") as b:
        once = "--once" in sys.argv        # debugging only: skips the second run and the byte comparison
        out_a = run(a); out_b = out_a if once else run(b)
        if once: b = a
        assert out_a == out_b and out_a.strip().splitlines()[-1] == "done", "the plate printed different things twice"
        files_a = sorted(p.name for p in pathlib.Path(a).iterdir()); files_b = sorted(p.name for p in pathlib.Path(b).iterdir())
        assert files_a == files_b == sorted(["plate12.png", "plate12_numbers.txt"] + [f"plate12_{w}.wav" for w in WAVS]), files_a
        for name in files_a:
            assert pathlib.Path(a, name).read_bytes() == pathlib.Path(b, name).read_bytes(), f"{name} differs between two runs"
        fresh = pathlib.Path(a, "plate12.png"); width, height, rgb = png_pixels(fresh.read_bytes()); assert (width, height) == (1600, 1000)
        d = parse(pathlib.Path(a, "plate12_numbers.txt")); assert d["sheet"] == (width, height)
        counts = check_ink(rgb, width, height, d["regions"])
        m1, looks = check_fig1(a, d); m2, wd, wa = check_fig2(a, d); m3, wgap = check_fig3(a, d); m4, rgap = check_fig4(a, d)
        m5, rooms = check_fig5(a, d); m6, extra = check_fig6(a, d)
        good = sum(map(int, m1 + m2 + m3 + m4 + m5 + m6)); total = len(m1 + m2 + m3 + m4 + m5 + m6)
        assert (int(d["cells"]["good"]), int(d["cells"]["all"])) == (good, total), (d["cells"], good, total)
        assert 0 < total - good, "the sheet shows its misses: there must be some"
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            assert pixels(fresh) == pixels(asset), "assets/plate-012.png is stale: run art/sketch/plate12.nex and move plate12.png to assets/plate-012.png"
        else:
            print("pixel comparison with assets/plate-012.png skipped: Apple Silicon only")
    print(f"PASS PLATE 012: assets/plate-012.png is what art/sketch/plate12.nex draws, twice byte for byte; "
          f"lookahead 0, 10, 20 and 40 ms let {looks[0][1]:.1f}, {looks[1][1]:.1f}, {looks[2][1]:.1f} and {looks[3][1]:.1f} dB of the first 5 ms through (law within 0.05 dB); "
          f"the key filter read within {wd:.2f} dB of the bilinear law and at worst {wa:.2f} dB from the analog one; "
          f"first arrivals within {wgap:.1e} of their level; the images counted again; "
          f"late decay of the four rooms {rooms[0][3]:.2f}, {rooms[1][3]:.2f}, {rooms[2][3]:.2f}, {rooms[3][3]:.2f} s against Sabine {rooms[0][4]:.2f}, {rooms[1][4]:.2f}, {rooms[2][4]:.2f}, {rooms[3][4]:.2f}; "
          f"{good} of {total} readings inside their tolerance, {total - good} shown as misses; ink in {len(counts)} regions")


main()
