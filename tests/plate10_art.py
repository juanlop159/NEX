#!/usr/bin/env python3
"""PLATE 010: the sheet must be exactly what art/sketch/plate10.nex draws today, from numbers measured while it draws.

The sheet is drawn by the Go host only: audio_delay, audio_reverb, audio_gate and audio_bands are host primitives and nexvm
does not have them. What replaces a second VM here is numpy, which shares no code with the sheet:

  * Determinism. The plate is run twice, in two empty directories: the sheet, the numbers file and every WAV it writes
    must be byte for byte the same.
  * The sheet. 1600 x 1000, and every figure has graphite in its region (the regions are read from the numbers file the
    plate writes, so the check cannot drift from the layout).
  * The sound. Every figure is drawn from WAVs the sheet wrote and read back. Each WAV is read here with Python's wave
    module and measured again with numpy:
      - Fig. 1, the echo: the whole file is simulated here as a feedback line (d[t] = x[t] + fb d[t-D], wet = d[t-D]) and every
        sample must be within one step of the 16 bit file; the 16 echoes, the two dry samples, the silence in between and the
        slope in dB per echo are read again and must equal what the sheet prints.
      - Fig. 2, the comb: the noise and the comb are simulated the same way; the 64 band powers (Hann 2048, bands log spaced
        from 40 Hz to 0.45 of the rate) are recomputed from the two files and must equal the sheet's; the transfer function
        read as FFT(out) / FFT(in) must equal 1 / (1 - fb z^-D) at the teeth; and every tooth reading (strongest band around it,
        its contrast with the valley) is recomputed, misses included.
      - Fig. 3, the room: the impulse response of each room is Fourier-transformed here and compared with the closed form of
        eight damped combs and four allpass stages (as tests/studio_fx_check.py does); the decay curve (backward energy
        integral), the RT60 by a straight line from -5 to -35 dB and the first crossings are recomputed, and the RT60 is also
        taken from the closed form, which has no 16 bit floor, and must agree within 2 percent.
      - Fig. 4, width: correlation and largest L-R are recomputed for the five widths; L and R at every width must equal the
        mix of the two sides read at width 1 (L = w1 A + w2 B, R = w2 A + w1 B) within one step of the file; width 0 must have
        L equal to R at every frame.
      - Fig. 5, the gate: the gate is simulated here (the gate is open when the last loud frame is within the hold; one pole
        attack and release) and must equal the file; the episodes (first and last loud frame, frames to 63 percent of the
        opening, hold, frames to 63 percent of the closing) are found again by a different algorithm and must be equal; the
        keyed pad is checked the same way with its key.
      - Every tick and cross of the sheet is recomputed from the files and the sheet's tally must be the sum.
  * The pixels are compared with assets/plate-010.png on Apple Silicon only (the math library differs elsewhere);
    everything above runs on every platform that has the host. Set NEX to use another host binary.
"""
import hashlib
import math
import os
import pathlib
import platform
import struct
import subprocess
import sys
import tempfile
import wave

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from nexvm_native import png_pixels  # noqa: E402

NEX = os.environ.get("NEX") or str(ROOT / "bin" / ("nex-darwin-arm64" if sys.platform == "darwin" else "nex-linux-amd64"))
PLATE = ROOT / "art" / "sketch" / "plate10.nex"
LSB = 1 / 32768
WAVS = ["click_8k", "click_16k", "echo", "noise", "comb", "room1", "room2", "room3", "width1", "width2", "width3", "width4", "width5",
        "gate_in", "gate_out", "pad", "key", "keyed"]


def run(cwd):
    r = subprocess.run([NEX, "run", str(PLATE)], cwd=cwd, capture_output=True, text=True,
                       env=dict(os.environ, NEX_NO_UPDATE="1"), timeout=1800)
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


def frames(ms, rate):
    return int(math.floor(ms * rate / 1000 + 0.5))


def close(a, b, tol, what):
    assert abs(a - b) <= tol, f"{what}: the sheet has {a!r}, numpy has {b!r}"


# ---------------------------------------------------------------- the numbers file
def parse(path):
    d = {"regions": {}, "tooth": [], "room": {}, "width": {}, "episode": {}, "key_window": {}}
    for ln in path.read_text().splitlines():
        t = ln.split()
        kv = dict(x.split("=", 1) for x in t[1:] if "=" in x)
        key = t[0]
        if key == "sheet":
            d["sheet"] = (int(t[1]), int(t[2]))
        elif key == "region":
            d["regions"][t[1]] = tuple(int(v) for v in t[2:6])
        elif key in ("echo", "comb", "gate", "keyed"):
            d[key] = kv
        elif key in ("echo_left", "echo_right", "bands_in", "bands_out", "pings", "key_starts"):
            d[key] = np.array([float(v) for v in t[1:]])
        elif key == "echo_dry":
            d[key] = (float(t[1]), float(t[2]))
        elif key == "tooth":
            d["tooth"].append(kv)
        elif key in ("room", "width", "episode"):
            d[key][int(t[1])] = kv
        elif key == "width_sides":
            d[key] = kv
        elif key == "key_window":
            d["key_window"][int(t[1])] = (int(t[2]), int(t[3]))
        elif key == "cells":
            d[key] = kv
    for need in ("sheet", "echo", "comb", "gate", "keyed", "echo_left", "echo_right", "bands_in", "bands_out", "cells", "width_sides"):
        assert need in d, need
    assert len(d["room"]) == 3 and len(d["width"]) == 5 and len(d["episode"]) == 2 and len(d["key_window"]) == 3
    return d


# ---------------------------------------------------------------- independent models
def ref_delay(x, D, fb, mix, total):
    """x[t] + fb d[t-D] stored in d; the wet signal is d[t-D]; the output mixes the dry input with it."""
    xp = np.zeros(total)
    xp[:len(x)] = x
    d = np.zeros(total)
    for t in range(total):
        d[t] = xp[t] + (fb * d[t - D] if t >= D else 0.0)
    wet = np.zeros(total)
    wet[D:] = d[:total - D]
    return (1 - mix) * xp + mix * wet


def band_edges(rate, nb):
    hi = min(16000, 0.45 * rate)
    return 40 * (hi / 40) ** (np.arange(nb + 1) / nb)


def band_power(l, r, rate, hop, nb):
    """audio_bands as defined, then the mean power over frames, in dB (what the sheet draws)."""
    n = 2048
    mono = (l + r) / 2
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    fr = np.arange(1, n // 2) * rate / n
    edges = band_edges(rate, nb)
    which = [(fr >= edges[b]) & (fr < edges[b + 1]) for b in range(nb)]
    nf = (len(mono) - n) // hop + 1
    acc = np.zeros(nb)
    for f in range(nf):
        mag = np.abs(np.fft.fft(mono[f * hop:f * hop + n] * win))[1:n // 2] / (n / 4)
        db = np.array([10 * math.log10(float(np.sum(mag[w] ** 2)) + 1e-12) for w in which])
        acc += 10 ** (db / 10)
    return 10 * np.log10(acc / nf), nf


def tooth_readings(bo, rate, nb, f0):
    edges = band_edges(rate, nb)
    centre = np.sqrt(edges[:-1] * edges[1:])
    hi = min(16000, 0.45 * rate)
    out = []
    k = 1
    while k * f0 < hi:
        fk = k * f0
        bk = int(math.floor(math.log(fk / 40) / math.log(hi / 40) * nb)) if 40 <= fk < hi else -1
        win = np.nonzero(np.abs(centre - fk) <= f0 / 2)[0]
        p = int(win[np.argmax(bo[win])]) if len(win) else -1
        val = np.nonzero(np.abs(centre - (fk + f0 / 2)) <= f0 / 4)[0]
        contrast = -99.0
        if len(val) and p >= 0:
            contrast = float(bo[p] - 10 * math.log10(float(np.mean(10 ** (bo[val] / 10)))))
        ok = int(p == bk and contrast >= 3)
        out.append((k, fk, bk, float(centre[p]), contrast, ok))
        k += 1
    return out


def edc_db(l, r):
    e = np.cumsum((l * l + r * r)[::-1])[::-1]
    with np.errstate(divide="ignore"):
        return 10 * np.log10(e / e[0])


def rt60_of(edc, rate):
    sel = (edc <= -5) & (edc >= -35)
    t = np.nonzero(sel)[0] / rate
    slope, icpt = np.polyfit(t, edc[sel], 1)
    first = lambda lim: float(np.nonzero(edc <= lim)[0][0] / rate)
    return -60 / slope, slope, first(-5), first(-35), first(-60)


def reverb_response(n, rate, room, damp, width, mix, amp):
    """The closed form of studio_fx_check.py: eight damped combs and four allpass a side, the right side 23 samples longer."""
    combs = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617]
    aps = [556, 441, 341, 225]
    z1 = np.exp(-1j * 2 * np.pi * np.arange(n) / n)
    fb = room * 0.28 + 0.7
    F = (1 - damp) / (1 - damp * z1)
    sc = rate / 44100

    def side(extra):
        s = np.zeros(n, dtype=complex)
        for l in combs:
            zl = z1 ** math.floor((l + extra) * sc + 0.5)
            s += zl / (1 - fb * F * zl)
        for l in aps:
            zl = z1 ** math.floor((l + extra) * sc + 0.5)
            s = s * (1.5 * zl - 1) / (1 - 0.5 * zl)
        return s

    a, b = 0.03 * amp * side(0), 0.03 * amp * side(23)
    w1, w2 = width / 2 + 0.5, (1 - width) / 2
    return (1 - mix) * amp + mix * 3 * (a * w1 + b * w2), (1 - mix) * amp + mix * 3 * (b * w1 + a * w2)


def ref_gate(x, y, key, rate, th, at, hold, rl, rg):
    """The gate is open at t when some frame in [t-H, t] had a key level at or above the threshold; one pole toward 1 or the floor."""
    n = len(x)
    H = frames(hold, rate)
    ca = math.exp(-1 / (rate * at / 1000))
    cr = math.exp(-1 / (rate * rl / 1000))
    kl, kr = key
    loud = np.maximum(np.abs(kl), np.abs(kr)) >= 10 ** (th / 20)
    last = np.maximum.accumulate(np.where(loud, np.arange(n), -10 ** 9))
    open_ = (np.arange(n) - last) <= H
    closed = 10 ** (rg / 20)
    g, gain = closed, np.zeros(n)
    for t in range(n):
        target = 1.0 if open_[t] else closed
        c = ca if target > g else cr
        g = c * g + (1 - c) * target
        gain[t] = g
    return x * gain, y * gain, loud


def episodes_of(xl, yl, loud, rate, hold, att, rel, rg):
    """Found with index arithmetic on the loud frames, not by scanning with a state machine."""
    H = frames(hold, rate)
    idx = np.nonzero(loud)[0]
    cut = np.nonzero(np.diff(idx) > H)[0]
    starts = np.concatenate(([0], cut + 1))
    ends = np.concatenate((cut, [len(idx) - 1]))
    g = yl / xl
    cl = 10 ** (rg / 20)
    out = []
    for s, e in zip(starts, ends):
        first, last = int(idx[s]), int(idx[e])
        g0 = float(g[first - 1]) if first > 0 else 1.0
        up = int(np.nonzero((g[first:] - g0) / (1 - g0) > 0.632)[0][0]) + 1
        dn = int(np.nonzero(g[last + 1:] < 0.999)[0][0]) + last + 1
        rl_ = int(np.nonzero((g[last + H + 1:] - cl) / (1 - cl) < 0.368)[0][0]) + 1
        out.append((first, last, up, dn - last - 1, rl_, g0, float(g[last + H])))
    return out


# ---------------------------------------------------------------- the checks
def check_ink(rgb, width, height, regions):
    assert set(regions) == {"fig1", "fig2", "fig3", "fig4", "fig5"}, sorted(regions)
    counts = {}
    for name, (x0, y0, x1, y1) in regions.items():
        assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height, (name, regions[name])
        a = np.frombuffer(bytes(rgb), dtype=np.uint8).reshape(height, width, 3)[y0:y1, x0:x1].astype(float)
        luma = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
        counts[name] = int(np.sum(luma < 130))
        assert counts[name] > 1500, f"{name} has almost no graphite: {counts[name]} dark pixels"
    return counts


def check_echo(tmp, d):
    e = d["echo"]
    rate = int(e["rate"])
    r, cl, _ = read_wav(pathlib.Path(tmp, e["click"]))
    assert r == rate
    amp = cl[0]
    close(float(e["amp"]), amp, 1e-12, "click amplitude")
    r, el, er = read_wav(pathlib.Path(tmp, e["wav"]))
    fb, mix = float(e["fb"]), float(e["mix"])
    dl, dr = int(e["delay_l"]), int(e["delay_r"])
    assert (dl, dr) == (frames(120, rate), frames(180, rate)) and (fb, mix) == (0.7, 0.75)
    n = len(el)
    assert n == 1 + frames(1200, rate)
    # the whole file against a feedback line simulated here
    x = np.zeros(1)
    x[0] = amp
    want_l, want_r = ref_delay(x, dl, fb, mix, n), ref_delay(x, dr, fb, mix, n)
    assert np.max(np.abs(el - want_l)) <= LSB and np.max(np.abs(er - want_r)) <= LSB, "echo file differs from the feedback line"
    kl, kr = int(e["kl"]), int(e["kr"])
    assert kl == (n - 1) // dl and kr == (n - 1) // dr
    ml, mr = el[[k * dl for k in range(1, kl + 1)]], er[[k * dr for k in range(1, kr + 1)]]
    assert np.allclose(d["echo_left"], ml, atol=1e-15) and np.allclose(d["echo_right"], mr, atol=1e-15)
    law = lambda k: mix * amp * fb ** (k - 1)
    worst = 0.0
    for k in range(1, kl + 1):
        worst = max(worst, abs(ml[k - 1] - law(k)))
    for k in range(1, kr + 1):
        worst = max(worst, abs(mr[k - 1] - law(k)))
    dry = (1 - mix) * amp
    worst = max(worst, abs(el[0] - dry), abs(er[0] - dry))
    close(float(e["worst"]), worst, 1e-12, "worst echo difference")
    assert worst <= LSB and d["echo_dry"] == (el[0], er[0])
    # nothing but the dry click and the echoes
    mask_l, mask_r = np.ones(n, bool), np.ones(n, bool)
    mask_l[[0] + [k * dl for k in range(1, kl + 1)]] = False
    mask_r[[0] + [k * dr for k in range(1, kr + 1)]] = False
    quiet = max(np.max(np.abs(el[mask_l])), np.max(np.abs(er[mask_r])))
    assert quiet == 0 and float(e["quiet"]) == 0
    # the slope of the level in dB per echo, left and right together
    ks = np.array(list(range(1, kl + 1)) + list(range(1, kr + 1)))
    ys = 20 * np.log10(np.concatenate((ml, mr)) / (mix * amp))
    slope = np.polyfit(ks, ys, 1)[0]
    close(float(e["slope"]), slope, 1e-9, "slope of the echoes")
    close(float(e["slope_w"]), 20 * math.log10(fb), 1e-12, "written slope")
    assert abs(slope - 20 * math.log10(fb)) <= 0.01
    return [abs(v - law(k)) <= LSB for k, v in zip(range(1, kl + 1), ml)] + [abs(v - law(k)) <= LSB for k, v in zip(range(1, kr + 1), mr)] \
        + [abs(el[0] - dry) <= LSB, abs(er[0] - dry) <= LSB, quiet == 0, abs(slope - 20 * math.log10(fb)) <= 0.01], worst, slope


def check_comb(tmp, d):
    c = d["comb"]
    rate, hop, nb, D, frames_n = int(c["rate"]), int(c["hop"]), int(c["nb"]), int(c["delay"]), int(c["frames"])
    fb, f0 = float(c["fb"]), float(c["f0"])
    assert (rate, D, fb, nb, hop) == (8000, frames(4, 8000), 0.85, 64, 512) and f0 == rate / D
    r, nl, nr = read_wav(pathlib.Path(tmp, c["in"]))
    r2, ol, orr = read_wav(pathlib.Path(tmp, c["wav"]))
    assert r == r2 == rate and np.array_equal(nl, nr) and np.array_equal(ol, orr)
    # the file is the noise through a 4 ms line with feedback 0.85, mix 1, tail 100 ms
    total = len(nl) + frames(100, rate)
    assert len(ol) == total
    assert np.max(np.abs(ol - ref_delay(nl, D, fb, 1.0, total))) <= LSB, "comb file differs from the feedback line"
    # the transfer function read from the two files, at the teeth
    n = total
    H = np.fft.fft(ol) / np.fft.fft(np.concatenate((nl, np.zeros(n - len(nl)))))
    assert n % D == 0
    for k in range(1, 9):
        b = k * (n // D)
        close(abs(H[b]), 1 / (1 - fb), 0.02 * 1 / (1 - fb), f"|H| at tooth {k}")
        valley = abs(H[b + n // D // 2]) if (n // D) % 2 == 0 else abs(H[b + n // D // 2])
        close(valley, 1 / (1 + fb), 0.05, f"|H| between teeth {k}")
    # the band spectra, recomputed
    bi, nf = band_power(nl, nr, rate, hop, nb)
    bo, nf2 = band_power(ol, orr, rate, hop, nb)
    assert nf == nf2 == frames_n or nf2 == frames_n
    assert np.max(np.abs(bi - d["bands_in"])) < 1e-6 and np.max(np.abs(bo - d["bands_out"])) < 1e-6, "band spectra differ"
    # the teeth: every reading, the misses too
    want = tooth_readings(bo, rate, nb, f0)
    assert len(want) == len(d["tooth"])
    marks = []
    for w, t in zip(want, d["tooth"]):
        k, fk, bk, ctr, con, ok = w
        assert int(t["k"]) == k and int(t["band"]) == bk and int(t["ok"]) == ok, (k, t, w)
        close(float(t["fk"]), fk, 1e-9, f"tooth {k} frequency")
        close(float(t["read"]), ctr, 1e-6, f"tooth {k} band centre")
        close(float(t["contrast"]), con, 1e-6, f"tooth {k} contrast")
        # a tooth that is read really stands where the law says: its band holds k / delay
        if ok:
            edges = band_edges(rate, nb)
            assert edges[bk] <= fk < edges[bk + 1]
        marks.append(bool(ok))
    assert marks[:8] == [True] * 8 and not all(marks), "the sheet says the comb has misses and teeth 1 to 8 are read"
    return marks, float(max(abs(H[k * (n // D)]) for k in range(1, 9)))


def check_rooms(tmp, d):
    out = []
    amp = read_wav(pathlib.Path(tmp, "plate10_click_16k.wav"))[1][0]
    rts = []
    for i in (1, 2, 3):
        rm = d["room"][i]
        rate = int(rm["rate"])
        room, damp = float(rm["room"]), float(rm["damp"])
        r, l, rr = read_wav(pathlib.Path(tmp, rm["wav"]))
        assert r == rate and len(l) == 1 + frames(9000, rate)
        edc = edc_db(l, rr)
        rt, slope, t5, t35, t60 = rt60_of(edc, rate)
        close(float(rm["rt60"]), rt, 1e-6 * rt, f"room {i} RT60")
        close(float(rm["slope"]), slope, 1e-6 * abs(slope), f"room {i} slope")
        for key, v in (("t5", t5), ("t35", t35), ("t60", t60)):
            close(float(rm[key]), v, 1e-9, f"room {i} {key}")
        # the closed form of the room, Fourier transformed back: no 16 bit floor
        HL, HR = reverb_response(len(l), rate, room, damp, 1.0, 1.0, amp)
        err = np.linalg.norm(np.fft.fft(l) - HL) / np.linalg.norm(HL)
        assert err < 0.02, f"room {i}: the file is not the closed form (relative error {err:.3g})"
        il, ir = np.fft.ifft(HL).real, np.fft.ifft(HR).real
        rt_ref = rt60_of(edc_db(il, ir), rate)[0]
        assert abs(rt_ref - rt) <= 0.02 * rt_ref, (i, rt, rt_ref)
        rts.append((room, rt, rt_ref, t60))
    assert rts[0][1] < rts[1][1] < rts[2][1], "a larger room must ring longer"
    return rts


def check_width(tmp, d):
    ws, rs, ms = [], [], []
    zs = []
    for i in range(1, 6):
        wd = d["width"][i]
        r, l, rr = read_wav(pathlib.Path(tmp, wd["wav"]))
        w = float(wd["w"])
        assert w == (i - 1) / 4 and float(wd["room"]) == 0.8 and float(wd["damp"]) == 0.3
        zs.append((l, rr))
        rho = float(np.sum(l * rr) / math.sqrt(np.sum(l * l) * np.sum(rr * rr)))
        close(float(wd["r"]), rho, 1e-9, f"width {w} correlation")
        close(float(wd["maxdiff"]), float(np.max(np.abs(l - rr))), 1e-12, f"width {w} largest L-R")
        ws.append(w)
        rs.append(rho)
        ms.append(float(np.max(np.abs(l - rr))))
    a, b = zs[4]
    sab = float(np.sum(a * b))
    close(float(d["width_sides"]["ea"]), float(np.sum(a * a)), 1e-9, "energy of side A")
    close(float(d["width_sides"]["eb"]), float(np.sum(b * b)), 1e-9, "energy of side B")
    close(float(d["width_sides"]["sab"]), sab, 1e-9, "A.B")
    marks = []
    for (l, rr), w, rho, i in zip(zs, ws, rs, range(1, 6)):
        w1, w2 = w / 2 + 0.5, (1 - w) / 2
        # the width mixes the two sides: L = w1 A + w2 B, R = w2 A + w1 B, to one step of the 16 bit file
        assert np.max(np.abs(l - (w1 * a + w2 * b))) <= 1.05 * LSB and np.max(np.abs(rr - (w2 * a + w1 * b))) <= 1.05 * LSB, f"width {w}: not the mix of the sides"
        ea, eb = float(np.sum(a * a)), float(np.sum(b * b))
        cov = w1 * w2 * (ea + eb) + (w1 ** 2 + w2 ** 2) * sab
        vl, vr = w1 ** 2 * ea + w2 ** 2 * eb + 2 * w1 * w2 * sab, w2 ** 2 * ea + w1 ** 2 * eb + 2 * w1 * w2 * sab
        pred = cov / math.sqrt(vl * vr)
        close(float(d["width"][i]["pred"]), pred, 1e-9, f"width {w} prediction")
        marks.append(abs(rho - pred) <= 0.001)
    assert ms[0] == 0, "at width 0 L and R must be equal at every frame"
    assert rs == sorted(rs, reverse=True) and rs[0] == 1.0
    return marks, max(abs(float(d["width"][i]["r"]) - float(d["width"][i]["pred"])) for i in range(1, 6))


def check_gate(tmp, d):
    g = d["gate"]
    rate = int(g["rate"])
    thr, at, hold, rel, rg = (float(g[k]) for k in ("thr", "attack", "hold", "release", "range"))
    assert (rate, thr, at, hold, rel, rg) == (8000, -26, 4, 80, 60, -30)
    r, xl, xr = read_wav(pathlib.Path(tmp, g["wav_in"]))
    r2, yl, yr = read_wav(pathlib.Path(tmp, g["wav_out"]))
    assert r == r2 == rate and len(xl) == len(yl)
    # the input is a carrier of constant magnitude (+ + - -): out / in is the gain, sample by sample
    sign = np.tile([1, 1, -1, -1], len(xl) // 4 + 1)[:len(xl)]
    ratio = np.abs(xl[1::2]) / np.abs(xl[0::2][:len(xl[1::2])])
    assert np.all(np.sign(xl) == sign) and np.mean(np.abs(ratio - 1) < 0.1) > 0.99, "the input is not a carrier of constant magnitude"
    wl, wr, loud = ref_gate(xl, xr, (xl, xr), rate, thr, at, hold, rel, rg)
    assert np.max(np.abs(wl - yl)) <= LSB and np.max(np.abs(wr - yr)) <= LSB, "gate file differs from the gate simulated here"
    eps = episodes_of(xl, yl, loud, rate, hold, at, rel, rg)
    assert len(eps) == 2 == len(d["episode"])
    marks = []
    for i, ep in enumerate(eps, 1):
        got = d["episode"][i]
        assert (int(got["first"]), int(got["last"]), int(got["up"]), int(got["hold"]), int(got["rel"])) == ep[:5], (i, got, ep)
        close(float(got["g0"]), ep[5], 1e-12, f"episode {i} gain before it opens")
        close(float(got["gend"]), ep[6], 1e-12, f"episode {i} gain at the end of the hold")
        marks += [abs(ep[2] - at * rate / 1000) <= 1, abs(ep[3] - frames(hold, rate)) <= 1, abs(ep[4] - rel * rate / 1000) <= 1]
        assert ep[6] > 0.9999, "the gate must still be open when the hold ends"
    close(float(g["closed"]), float(yl[10] / xl[10]), 1e-12, "gain while closed")
    closed_db = 20 * math.log10(yl[10] / xl[10])
    marks.append(abs(closed_db - rg) <= 0.2)
    # the second episode joins pings 2 and 3: the third arrives inside the hold of the second
    pings = d["pings"]
    assert len(pings) == 9 and pings[6] - pings[3] < hold + 100 and eps[1][0] / rate * 1000 < pings[6]
    return marks, eps, closed_db


def check_keyed(tmp, d):
    k = d["keyed"]
    rate = int(k["rate"])
    thr, at, hold, rel, rg = (float(k[x]) for x in ("thr", "attack", "hold", "release", "range"))
    assert (rate, thr, at, hold, rel, rg) == (8000, -20, 2, 40, 30, -40)
    _, pl, pr = read_wav(pathlib.Path(tmp, k["pad"]))
    _, kl, kr = read_wav(pathlib.Path(tmp, k["key"]))
    _, ol, orr = read_wav(pathlib.Path(tmp, k["out"]))
    # the pad is louder than the threshold all the time, yet the gate is shut except around the key
    assert np.min(np.abs(pl)) > 10 ** (thr / 20), "the pad must be above the threshold at every frame"
    wl, wr, loud = ref_gate(pl, pr, (kl, kr), rate, thr, at, hold, rel, rg)
    assert np.max(np.abs(wl - ol)) <= LSB and np.max(np.abs(wr - orr)) <= LSB, "keyed file differs from the gate simulated here"
    starts = [int(v) for v in d["key_starts"]]
    cl = int(k["click"])
    assert cl == frames(10, rate) and starts == [frames(100, rate), frames(350, rate), frames(600, rate)]
    for s in starts:
        assert np.all(loud[s:s + cl]) and not loud[s - 1] and not loud[s + cl]
    g = ol / pl
    for i, s in enumerate(starts, 1):
        hi = starts[i] if i < 3 else len(g)
        idx = np.nonzero(g[s:hi] >= 0.5)[0]
        assert d["key_window"][i] == (s + int(idx[0]), s + int(idx[-1])), (i, d["key_window"][i])
    closed_db = 20 * math.log10(g[10])
    close(float(k["closed_db"]), closed_db, 1e-9, "keyed gain while closed")
    return abs(closed_db - rg) <= 0.2, [(b - a + 1) * 1000 / rate for a, b in (d["key_window"][i] for i in (1, 2, 3))]


def main():
    asset = ROOT / "assets" / "plate-010.png"
    assert struct.unpack(">II", asset.read_bytes()[16:24]) == (1600, 1000)
    with tempfile.TemporaryDirectory(prefix="plate10_a_") as a, tempfile.TemporaryDirectory(prefix="plate10_b_") as b:
        out_a, out_b = run(a), run(b)
        assert out_a == out_b and out_a.strip().splitlines()[-1] == "done", "the plate printed different things twice"
        files_a = sorted(p.name for p in pathlib.Path(a).iterdir())
        files_b = sorted(p.name for p in pathlib.Path(b).iterdir())
        assert files_a == files_b and "plate10.png" in files_a and "plate10_numbers.txt" in files_a, files_a
        assert files_a == sorted(["plate10.png", "plate10_numbers.txt"] + [f"plate10_{w}.wav" for w in WAVS]), files_a
        for name in files_a:
            assert pathlib.Path(a, name).read_bytes() == pathlib.Path(b, name).read_bytes(), f"{name} differs between two runs"
        fresh = pathlib.Path(a, "plate10.png")
        width, height, rgb = png_pixels(fresh.read_bytes())
        assert (width, height) == (1600, 1000)
        d = parse(pathlib.Path(a, "plate10_numbers.txt"))
        assert d["sheet"] == (width, height)
        counts = check_ink(rgb, width, height, d["regions"])
        m_echo, worst, slope = check_echo(a, d)
        m_comb, hpeak = check_comb(a, d)
        rooms = check_rooms(a, d)
        m_width, wgap = check_width(a, d)
        m_gate, eps, closed_db = check_gate(a, d)
        m_key, windows = check_keyed(a, d)
        good = sum(map(int, m_echo)) + sum(map(int, m_comb)) + sum(map(int, m_width)) + sum(map(int, m_gate)) + int(m_key)
        total = len(m_echo) + len(m_comb) + len(m_width) + len(m_gate) + 1
        assert (int(d["cells"]["good"]), int(d["cells"]["all"])) == (good, total), (d["cells"], good, total)
        # the only misses are the teeth the sheet draws as crosses
        assert total - good == len(m_comb) - sum(m_comb) >= 1, "every reading but the unresolved teeth must be inside its tolerance"
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            assert pixels(fresh) == pixels(asset), "assets/plate-010.png is stale: run art/sketch/plate10.nex and move plate10.png to assets/plate-010.png"
        else:
            print("pixel comparison with assets/plate-010.png skipped: Apple Silicon only")
    print(f"PASS PLATE 010: assets/plate-010.png is what art/sketch/plate10.nex draws, twice byte for byte; "
          f"echo worst difference {worst:.5f} (one 16 bit step is {LSB:.5f}), slope {slope:.2f} dB per echo; "
          f"comb teeth 1 to 8 at k / delay, |H| {hpeak:.2f} at the tallest; "
          f"RT60 {rooms[0][1]:.2f}, {rooms[1][1]:.2f} and {rooms[2][1]:.2f} s (closed form {rooms[0][2]:.2f}, {rooms[1][2]:.2f}, {rooms[2][2]:.2f}); "
          f"width mix equals the sides, worst gap to the model {wgap:.5f}; "
          f"gate attack {eps[0][2]} frames, hold {eps[0][3]}, release {eps[0][4]} and {eps[1][4]}, closed {closed_db:.2f} dB; "
          f"keyed pad open {windows[0]:.1f} ms; {good} of {total} readings inside their tolerance, {total - good} shown as misses; "
          f"ink in {len(counts)} regions")


main()
