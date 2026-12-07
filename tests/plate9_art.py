#!/usr/bin/env python3
"""PLATE 009: the sheet must be exactly what art/sketch/plate9.nex draws today, from numbers measured while it draws.

The sheet is drawn by the Go host only: audio_flux and audio_chroma are host primitives and nexvm does not have them.
What replaces a second VM here is numpy, which shares no code with the sheet:

  * Determinism. The plate is run twice, in two empty directories: the sheet, the numbers file and every WAV it writes
    must be byte for byte the same.
  * The sheet. 1600 x 1000, and every figure has graphite in its region (the regions are read from the numbers file the
    plate writes, so the check cannot drift from the layout).
  * The sound. Every piece the sheet listens to is a WAV it wrote and read back. Each WAV is read here with Python's
    wave module and measured again with numpy:
      - the onset strength by its definition (Hann window of 2048, log(1 + 100 |X|), positive change, up to 8 kHz;
        the same definition tests/listen_check.py checks the kernel against) and the tempo from the autocorrelation of
        it, at whole beats far apart so that a frame of error is a fraction of a percent: it must be within 1 percent
        of the tempo printed on the sheet, or exactly half of it for the piece the sheet marks as a miss;
      - the twelve note shares and the key by Krumhansl and Kessler's ratings with the overtones of li_profile: the
        printed key, its correlation, the runner-up and all 24 correlations must agree;
      - the beats per bar, from a beat grid found here, and the swing ratio of the two swing pieces and of the swung and
        straight rows, from the beat folded on itself;
      - every tick and cross of the table is recomputed from the written values and the values measured here.
  * The pixels are compared with assets/plate-009.png on Apple Silicon only (the math library differs elsewhere);
    everything above runs on every platform that has the host. Set NEX to use another host binary.
"""
import hashlib
import math
import os
import pathlib
import platform
import re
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
PLATE = ROOT / "art" / "sketch" / "plate9.nex"
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
KK = {0: [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
      1: [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]}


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
    return rate, (v[0::2] + v[1::2]) / 2


# ---------------------------------------------------------------- the numbers file
def parse(path):
    sheet, regions, main, swings, rows, cells = None, {}, None, {}, {}, None
    corr24 = shares = None
    for ln in path.read_text().splitlines():
        t = ln.split()
        kv = dict(x.split("=", 1) for x in t[1:] if "=" in x)
        if t[0] == "sheet":
            sheet = (int(t[1]), int(t[2]), int(kv["rate"]), int(kv["hop"]))
        elif t[0] == "region":
            regions[t[1]] = tuple(int(v) for v in t[2:6])
        elif t[0] == "main":
            main = kv
        elif t[0] == "corr24":
            corr24 = np.array([float(v) for v in t[1:]])
        elif t[0] == "shares":
            shares = np.array([float(v) for v in t[1:]])
        elif t[0] in ("swing_a", "swing_b"):
            swings[t[0]] = kv
        elif t[0] == "row":
            rows[int(t[1])] = kv
        elif t[0] == "cells":
            cells = kv
    assert sheet and main and corr24 is not None and shares is not None and len(rows) == 6 and len(swings) == 2 and cells
    return sheet, regions, main, corr24, shares, swings, rows, cells


# ---------------------------------------------------------------- the measurements, in numpy
def flux_of(mono, rate, hop):
    n = 2048
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    kmax = int(min(n // 2 - 1, 8000 * n / rate))
    frames = (len(mono) - n) // hop + 1
    out, prev = np.zeros(frames), np.zeros(n // 2)
    for f in range(frames):
        lg = np.log1p(100 * np.abs(np.fft.fft(mono[f * hop:f * hop + n] * win))[:n // 2] / (n / 4))
        out[f] = float(np.sum(np.maximum(0, lg[1:kmax + 1] - prev[1:kmax + 1]))) if f else 0.0
        prev = lg
    return out


def chroma_of(mono, rate, hop):
    n = 8192
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    fr = np.arange(n // 2) * rate / n
    lo, hi = 440 * 2 ** ((36 - 69) / 12), 440 * 2 ** ((96 - 69) / 12)
    bins = np.nonzero((fr >= lo) & (fr < hi))[0]
    cls = np.array([int(round(69 + 12 * math.log2(fr[k] / 440))) % 12 for k in bins])
    out = []
    for f in range((len(mono) - n) // hop + 1):
        mag = np.abs(np.fft.fft(mono[f * hop:f * hop + n] * win))[:n // 2] / (n / 4)
        c = np.zeros(12)
        np.add.at(c, cls, mag[bins] ** 2)
        out.append(c)
    return np.array(out)


def shares_of(chroma):
    """Each frame divided by its own total, frames with almost no energy left out, then added."""
    tot = chroma.sum(axis=1)
    keep = tot > 1e-8
    return (chroma[keep] / tot[keep, None]).sum(axis=0)


def profile(mode):
    r, p = KK[mode], np.zeros(12)
    for i in range(12):
        p[i] += r[i] * (1 + 0.6 + 0.216)
        p[(i + 7) % 12] += r[i] * (0.36 + 0.07776)
        p[(i + 4) % 12] += r[i] * 0.1296
    return p


def corr24_of(shares):
    s = np.sqrt(shares)
    out = np.zeros(24)
    for mode in (0, 1):
        for t in range(12):
            out[mode * 12 + t] = np.corrcoef(np.roll(s, -t), profile(mode))[0, 1]
    return out


def key_name(idx):
    return f"{NAMES[idx % 12]} {'minor' if idx >= 12 else 'major'}"


def tempo_of(flux, fps, written):
    """Autocorrelation peak of the onset strength at the largest whole number of beats that fits, near the written tempo."""
    f = flux - flux.mean()
    n = len(f)
    var = float(np.sum(f * f)) / n

    def acf(lag):
        return float(np.sum(f[:n - lag] * f[lag:])) / (n - lag) / var

    p0 = 60 * fps / written
    m = max(k for k in range(1, 17) if k * p0 * 1.05 < n / 2)
    c = m * p0
    lags = list(range(int(c * 0.97), int(c * 1.03) + 2))
    r = [acf(l) for l in lags]
    i = max(range(1, len(lags) - 1), key=lambda j: r[j])
    d = r[i - 1] - 2 * r[i] + r[i + 1]
    pos = lags[i] + (0.5 * (r[i - 1] - r[i + 1]) / d if d < 0 else 0)
    return 60 * fps * m / pos, acf(round(p0)), m


def beat_grid(flux, fps, bpm):
    """A grid at `bpm` laid where the onsets are strongest; each beat takes the largest onset within a tenth of a beat."""
    period = 60 * fps / bpm
    n = len(flux)
    best, phase = -1.0, 0.0
    for off in np.arange(0, period, 0.25):
        idx = np.round(off + period * np.arange(int((n - 2 - off) / period) + 1)).astype(int)
        s = float(flux[idx[idx < n]].mean())
        if s > best:
            best, phase = s, off
    w = max(1, int(period / 10))
    strengths = []
    k = 0
    top = flux.max()
    last = int(np.nonzero(flux > 0.1 * top)[0].max())
    while phase + k * period <= last + w and phase + k * period < n - 1:
        c = int(round(phase + k * period))
        strengths.append(float(flux[max(0, c - w):c + w + 1].max()))
        k += 1
    return period, phase, np.array(strengths)


def metre_of(flux, fps, bpm):
    _, _, st = beat_grid(flux, fps, bpm)
    d = st - st.mean()
    r = {l: float(np.sum(d[:len(d) - l] * d[l:])) / (len(d) - l) / (float(np.sum(d * d)) / len(d)) for l in range(1, 6)}
    beats = max((2, 3, 4), key=lambda b: r[b])
    return beats, r[beats], len(st)


def swing_of(flux, fps, bpm, bins=48):
    period, phase, _ = beat_grid(flux, fps, bpm)
    x = (np.arange(len(flux)) - phase) / period
    b = np.floor((x - np.floor(x)) * bins + 0.5).astype(int) % bins
    prof = np.array([flux[b == i].mean() if np.any(b == i) else 0.0 for i in range(bins)])
    on = max(prof[0], prof[1], prof[-1])
    base = prof.min()
    cand = [i for i in range(int(0.3 * bins), int(0.8 * bins) + 1) if prof[i] > prof[i - 1] and prof[i] >= prof[i + 1]]
    if not cand or on <= base:
        return 0.0, 0.0
    i = max(cand, key=lambda j: prof[j])
    v = prof[i - 2:i + 3] - base
    return float(np.sum(v * np.arange(i - 2, i + 3)) / np.sum(v) / bins), float((prof[i] - base) / (on - base))


# ---------------------------------------------------------------- the checks
def check_ink(rgb, width, height, regions):
    assert set(regions) == {"fig1", "fig2", "fig3", "fig4", "fig5", "path"}, sorted(regions)
    counts = {}
    for name, (x0, y0, x1, y1) in regions.items():
        assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height, (name, regions[name])
        a = np.frombuffer(bytes(rgb), dtype=np.uint8).reshape(height, width, 3)[y0:y1, x0:x1].astype(float)
        luma = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
        counts[name] = int(np.sum(luma < 130))
        assert counts[name] > 1500, f"{name} has almost no graphite: {counts[name]} dark pixels"
    return counts


def read_pieces(tmp, main, swings, rows, rate, hop):
    out = {}
    files = {"main": main["wav"], "swing_a": swings["swing_a"]["wav"], "swing_b": swings["swing_b"]["wav"]}
    files.update({f"row{k}": rows[k]["wav"] for k in rows})
    for name, wav in files.items():
        r, mono = read_wav(pathlib.Path(tmp, wav))
        assert r == rate
        out[name] = (mono, flux_of(mono, rate, hop))
    return out


def tolerance_tempo(printed, got, written, name, may_be_half):
    if abs(printed - got) <= 0.01 * got:
        return "equal"
    assert may_be_half and abs(printed - got / 2) <= 0.01 * got / 2 and abs(printed - written) > 0.01 * written, \
        f"{name}: the sheet prints {printed:.2f} BPM, numpy measures {got:.2f}"
    return "half"


def check_sound(tmp, main, corr24, shares, swings, rows, rate, hop):
    fps = rate / hop
    pieces = read_pieces(tmp, main, swings, rows, rate, hop)
    report = {}
    # ---- the waltz of figs. 1, 2 and 3
    mono, flux = pieces["main"]
    written = float(main["written_bpm"])
    printed = float(main["bpm"])
    got, _, m = tempo_of(flux, fps, written)
    assert tolerance_tempo(printed, got, written, "main", False) == "equal"
    assert main["bpm_p"] == f"{printed:.1f}" and abs(float(main["bpm_p"]) - got) <= 0.01 * got
    report["tempo"] = (printed, got, m)
    chroma = chroma_of(mono, rate, hop * 8)
    sh = shares_of(chroma)
    assert np.max(np.abs(sh - shares)) < 1e-6 * sh.sum(), (sh, shares)
    c24 = corr24_of(sh)
    assert np.max(np.abs(c24 - corr24)) < 1e-6, np.max(np.abs(c24 - corr24))
    order = np.argsort(-c24)
    best, second = int(order[0]), int(order[1])
    assert key_name(best).replace(" ", "_") == main["key_name"] == main["written_key"], (key_name(best), main["key_name"])
    assert key_name(second).replace(" ", "_") == main["runner_name"], (key_name(second), main["runner_name"])
    assert abs(c24[best] - float(main["key_corr"])) < 1e-6 and abs(c24[second] - float(main["runner_corr"])) < 1e-6
    assert main["key_p"] == f"{c24[best]:.2f}" and main["runner_p"] == f"{c24[second]:.2f}", (main["key_p"], c24[best])
    assert int(main["key_tonic"]) == best % 12 and int(main["key_mode"]) == best // 12
    report["key"] = (key_name(best), c24[best], key_name(second), c24[second])
    beats, strength, nb = metre_of(flux, fps, got)
    assert beats == int(main["beats"]) == int(main["written_beats"]), (beats, main["beats"])
    assert abs(strength - float(main["metre_strength"])) < 0.05, (strength, main["metre_strength"])
    report["metre"] = (beats, strength, nb)
    # ---- the two swing pieces of fig. 4
    for name, want in (("swing_a", 0.5), ("swing_b", 2 / 3)):
        mono_s, flux_s = pieces[name]
        sw = swings[name]
        tp = float(sw["bpm"])
        tg, _, _ = tempo_of(flux_s, fps, float(sw["written_bpm"]))
        assert abs(tp - tg) <= 0.01 * tg, (name, tp, tg)
        ratio, strength = swing_of(flux_s, fps, tg)
        assert abs(ratio - float(sw["ratio"])) < 0.03 and abs(ratio - want) < 0.04, (name, ratio, sw["ratio"])
        assert abs(float(sw["written_ratio"]) - want) < 0.001 and abs(float(sw["ratio"]) - want) < 0.04
        assert abs(strength - float(sw["strength"])) < 0.08 and strength > 0.2, (name, strength, sw["strength"])
        report[name] = (float(sw["ratio"]), ratio, float(sw["strength"]), strength)
    # ---- the table of fig. 5, every cell
    misses, ticks = 0, 0
    for k in sorted(rows):
        r = rows[k]
        mono_r, flux_r = pieces[f"row{k}"]
        w_bpm, w_beats, w_tonic, w_minor, w_swing = (int(r[x]) for x in ("w_bpm", "w_beats", "w_tonic", "w_minor", "w_swing"))
        printed = float(r["bpm"])
        got, _, _ = tempo_of(flux_r, fps, w_bpm)
        half = tolerance_tempo(printed, got, w_bpm, f"row {k}", w_bpm >= 165) == "half"
        assert r["bpm_p"] == f"{printed:.1f}"
        # the key
        c24r = corr24_of(shares_of(chroma_of(mono_r, rate, hop * 8)))
        top = int(np.argmax(c24r))
        assert (int(r["tonic"]), int(r["mode"])) == (top % 12, top // 12), (k, key_name(top), r["tonic"], r["mode"])
        assert abs(c24r[top] - float(r["key_corr"])) < 1e-6
        # metre and swing at the tempo the sheet printed
        used = printed
        beats, _, _ = metre_of(flux_r, fps, used)
        assert beats == int(r["beats"]), (k, beats, r["beats"])
        ratio, strength = swing_of(flux_r, fps, used)
        if float(r["strength"]) < 0.1:
            assert strength < 0.1 and r["ratio_p"] == "NONE", (k, strength, r["strength"])
        else:
            assert abs(ratio - float(r["ratio"])) < 0.03 and r["ratio_p"] == f"{float(r['ratio']):.2f}", (k, ratio, r["ratio"])
        # the four marks, recomputed from what the score says and what was measured here
        ok_t = int(abs(printed - w_bpm) <= 0.01 * w_bpm)
        ok_m = int(beats == w_beats)
        ok_k = int((top % 12, top // 12) == (w_tonic, w_minor))
        if w_swing == 0:
            ok_s = int(strength < 0.1)
        else:
            want = 0.5 if w_swing == 1 else 0.6667
            ok_s = int(strength > 0.2 and abs(ratio - want) < 0.04)
        marks = [int(x) for x in r["ok"].split(",")]
        assert marks == [ok_t, ok_m, ok_k, ok_s], (k, marks, [ok_t, ok_m, ok_k, ok_s])
        ticks += sum(marks)
        misses += 4 - sum(marks)
        if half:
            assert marks[0] == 0 and w_bpm >= 165, "a half-tempo reading must be shown as a miss"
    assert ticks == int(cells_good(rows)) and ticks + misses == 24
    assert misses >= 1, "the sheet must show at least one miss"
    return report, ticks, misses


def cells_good(rows):
    return sum(sum(int(x) for x in rows[k]["ok"].split(",")) for k in rows)


def main():
    asset = ROOT / "assets" / "plate-009.png"
    assert struct.unpack(">II", asset.read_bytes()[16:24]) == (1600, 1000)
    with tempfile.TemporaryDirectory(prefix="plate9_a_") as a, tempfile.TemporaryDirectory(prefix="plate9_b_") as b:
        out_a, out_b = run(a), run(b)
        assert out_a == out_b and out_a.strip().splitlines()[-1] == "done", "the plate printed different things twice"
        files_a = sorted(p.name for p in pathlib.Path(a).iterdir())
        files_b = sorted(p.name for p in pathlib.Path(b).iterdir())
        assert files_a == files_b and "plate9.png" in files_a and "plate9_numbers.txt" in files_a and "plate9_piece.wav" in files_a, files_a
        assert len(files_a) == 11, files_a
        for name in files_a:
            assert pathlib.Path(a, name).read_bytes() == pathlib.Path(b, name).read_bytes(), f"{name} differs between two runs"
        fresh = pathlib.Path(a, "plate9.png")
        width, height, rgb = png_pixels(fresh.read_bytes())
        assert (width, height) == (1600, 1000)
        (sw, sh, rate, hop), regions, main_kv, corr24, shares, swings, rows, cells = parse(pathlib.Path(a, "plate9_numbers.txt"))
        assert (sw, sh) == (width, height) and rate == 16000 and hop == rate // 125
        counts = check_ink(rgb, width, height, regions)
        report, ticks, misses = check_sound(a, main_kv, corr24, shares, swings, rows, rate, hop)
        assert int(cells["good"]) == ticks and int(cells["all"]) == ticks + misses
        miss_row = int(cells["first_miss_row"])
        assert 1 <= miss_row <= 6 and int(rows[miss_row]["ok"].split(",")[0]) == 0 and int(rows[miss_row]["w_bpm"]) >= 165
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            assert pixels(fresh) == pixels(asset), "assets/plate-009.png is stale: run art/sketch/plate9.nex and move plate9.png to assets/plate-009.png"
        else:
            print("pixel comparison with assets/plate-009.png skipped: Apple Silicon only")
    t, g, m = report["tempo"]
    k, kc, rk, rc = report["key"]
    print(f"PASS PLATE 009: assets/plate-009.png is what art/sketch/plate9.nex draws, twice byte for byte; waltz read {t:.1f} BPM "
          f"(numpy {g:.1f}), {report['metre'][0]} beats a bar, {k} r {kc:.2f} (runner-up {rk} r {rc:.2f}); swing "
          f"{report['swing_a'][0]:.2f} and {report['swing_b'][0]:.2f} (numpy {report['swing_a'][1]:.2f} and {report['swing_b'][1]:.2f}); "
          f"{ticks} of {ticks + misses} cells of the table as written, {misses} shown as misses (row {miss_row}); "
          f"ink in {len(counts)} regions")


main()
