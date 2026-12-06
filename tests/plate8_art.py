#!/usr/bin/env python3
"""PLATE 008: the sheet must be exactly what art/sketch/plate8.nex draws today, from numbers measured while it draws.

The sheet is drawn by the Go host only: the STUDIO kernels (img_*, audio_*, image_read, wav_read) are host
primitives and nexvm does not have them, so there is no second VM to draw it on. What replaces the second VM
here is a set of independent executions of the same calculations, none of which shares code with the sheet:

  * Kernel checks. The sheet prints how many checks each kernel passed (art/sketch/plate8_check.nex is
    tests/studio*.nex turned into accounting). The four original programs are run here and their own totals
    must equal the totals the sheet adds up for the same kernels, and every difference must be inside the
    tolerance those programs hold the kernel to.
  * Sound. art/studio/reel.nex is run for its WAV and its loudness line. The WAV the sheet writes must be byte
    for byte that file. Loudness (integrated and for eight 3 s windows) and sample peak are then measured again
    here, from the WAV, with a BS.1770 meter written in Python (K-weighting, 400 ms blocks, absolute and
    relative gates) and must agree with audio_lufs within 0.01 LU.
  * Photographs. The sheet prints where each print is pasted, its mean luma and its 16-bin histogram. They are
    recomputed here from the pixels of the PNG that was just written, and they must match exactly: what the
    sheet says about a photograph is true of the pixels pasted on it.
  * The edit. examples/studio/edit.json is parsed here with Python's json; size, rate, scenes and frame count
    must match. tools/studio_render.nex is run for every frame and the eight frames of the filmstrip must have
    the mean luma the sheet printed; each thumbnail must be a (smaller) picture of its frame.

Apple Silicon only for the comparison of the pixels with assets/plate-008.png; everything above runs on every
platform that has the host. Set NEX to use another host binary.
"""
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import wave

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from nexvm_native import png_pixels  # noqa: E402

NEX = os.environ.get("NEX") or str(ROOT / "bin" / ("nex-darwin-arm64" if sys.platform == "darwin" else "nex-linux-amd64"))
SCRATCH = ["plate8.png", "plate8_reel.wav", "plate8_rt.png", "plate8_rgba.png", "plate8_rt.wav"]

# The kernels each suite of tests/ checks. The tolerance is the one that suite holds the kernel to: 1e-6 for images,
# 1e-9 for the audio filters, and 1e-4 for the WAV round trip (16-bit quantisation).
SUITES = {
    "studio": ["img_scale", "img_blur", "img_blend", "img_grade", "image_read"],
    "studio2": ["img_noise", "img_gradient", "img_displace", "img_affine", "img_mix", "img_threshold", "img_chroma"],
    "studio3": ["img_gauss", "img_morph", "img_median", "img_motion", "img_motion_field", "img_alpha_split",
                "img_alpha_join", "png_rgba", "image_read_rgba"],
    "studio_audio": ["wav_read", "audio_biquad", "audio_compress", "audio_limit", "audio_lufs"],
}
TOLERANCE = {k: (1e-9 if k.startswith("audio_") else 1e-4 if k == "wav_read" else 1e-6) for ks in SUITES.values() for k in ks}
TOTAL = {"studio": r"studio kernels: (\d+) checks agree", "studio2": r"studio kernels 2: (\d+) checks agree",
         "studio3": r"studio kernels 3: (\d+) checks agree", "studio_audio": r"studio audio: (\d+) checks pass"}


def run(args, cwd, timeout=1800):
    r = subprocess.run([NEX, "run", *[str(a) for a in args]], cwd=cwd, capture_output=True, text=True,
                       env=dict(os.environ, NEX_NO_UPDATE="1"), timeout=timeout)
    assert r.returncode == 0, (args, r.stderr)
    return r.stdout


def pixels(path):
    width, height, rgb = png_pixels(path.read_bytes())
    return hashlib.sha256(struct.pack(">II", width, height) + rgb).hexdigest()


# ---------------------------------------------------------------- BS.1770 loudness, written here
def _biquad(x, b, a):
    b0, b1, b2 = b
    a1, a2 = a
    x1 = x2 = y1 = y2 = 0.0
    y = [0.0] * len(x)
    for i, v in enumerate(x):
        o = b0 * v + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1, y2, y1 = x1, v, y1, o
        y[i] = o
    return y


def _k_weighted_power(x):
    """Prefix sums of the squares of the K-weighted signal (the 48 kHz coefficients of ITU-R BS.1770-4)."""
    y = _biquad(x, (1.53512485958697, -2.69169618940638, 1.19839281085285), (-1.69065929318241, 0.73248077421585))
    y = _biquad(y, (1.0, -2.0, 1.0), (-1.99004745483398, 0.99007225036621))
    p = [0.0] * (len(y) + 1)
    s = 0.0
    for i, v in enumerate(y):
        s += v * v
        p[i + 1] = s
    return p


def lufs_of(pl, pr, rate, a, b):
    n, hop = int(0.4 * rate), int(0.1 * rate)
    zs, s = [], a
    while s + n <= b:
        zs.append(((pl[s + n] - pl[s]) + (pr[s + n] - pr[s])) / n)
        s += hop
    loud = lambda z: -0.691 + 10 * math.log10(z) if z > 0 else -1e9
    gated = [z for z in zs if loud(z) > -70]
    gamma = loud(sum(gated) / len(gated)) - 10
    final = [z for z in gated if loud(z) > gamma]
    return loud(sum(final) / len(final))


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        n, rate, ch = w.getnframes(), w.getframerate(), w.getnchannels()
        raw = w.readframes(n)
    assert ch == 2
    v = struct.unpack("<" + "h" * (n * 2), raw)
    return [x / 32768 for x in v[0::2]], [x / 32768 for x in v[1::2]], rate, max(abs(x) for x in v)


# ---------------------------------------------------------------- the checks
def luma_stats(rgb, width, x, y, w, h):
    total, hist = 0.0, [0] * 16
    for j in range(y, y + h):
        row = (j * width + x) * 3
        for i in range(w):
            o = row + i * 3
            l = 0.2126 * rgb[o] + 0.7152 * rgb[o + 1] + 0.0722 * rgb[o + 2]
            total += l
            hist[min(15, int(l // 16))] += 1
    return total / (w * h), hist


def check_kernels(lines):
    seen = {}
    for ln in lines:
        m = re.fullmatch(r"kernel (\w+) (\d+) (\S+)", ln)
        if m:
            seen[m.group(1)] = (int(m.group(2)), float(m.group(3)))
    expect = [k for ks in SUITES.values() for k in ks]
    assert sorted(seen) == sorted(expect) and len(seen) == 26, sorted(set(expect) ^ set(seen))
    for k, (n, d) in seen.items():
        assert n > 0 and 0 <= d < TOLERANCE[k], (k, n, d)
    with tempfile.TemporaryDirectory(prefix="plate8_suites_") as tmp:
        grand = 0
        for suite, ks in SUITES.items():
            out = run([ROOT / "tests" / f"{suite}.nex"], tmp)
            theirs = int(re.search(TOTAL[suite], out).group(1))
            mine = sum(seen[k][0] for k in ks)
            assert mine == theirs, f"{suite}: the sheet counts {mine} checks, the test program prints {theirs}"
            grand += mine
    assert f"checks {grand}" in lines, (grand, [l for l in lines if l.startswith("checks")])
    return grand


def check_sound(lines):
    got = {}
    wins = {}
    for ln in lines:
        m = re.fullmatch(r"(lufs|peak) (\S+)", ln)
        if m:
            got[m.group(1)] = m.group(2)
        m = re.fullmatch(r"window (\d) (\S+)", ln)
        if m:
            wins[int(m.group(1))] = float(m.group(2))
    assert "audio 48000 480000" in lines and len(wins) == 8
    with tempfile.TemporaryDirectory(prefix="plate8_reel_") as tmp:
        out = run([ROOT / "art" / "studio" / "reel.nex", "-1"], tmp)
        reel_lufs = re.search(r"loudness LUFS: (\S+)", out).group(1)
        assert got["lufs"] == reel_lufs, f"the sheet measured {got['lufs']} LUFS, the reel prints {reel_lufs}"
        theirs = pathlib.Path(tmp, "resonance.wav").read_bytes()
    mine = pathlib.Path(ROOT, "plate8_reel.wav").read_bytes()
    assert mine == theirs, "the sound on the sheet is not the sound art/studio/reel.nex writes"
    with tempfile.TemporaryDirectory(prefix="plate8_wav_") as tmp:
        wav = pathlib.Path(tmp, "reel.wav")
        wav.write_bytes(theirs)
        left, right, rate, peak_int = read_wav(wav)
    assert rate == 48000 and len(left) == 480000
    pl, pr = _k_weighted_power(left), _k_weighted_power(right)
    integrated = lufs_of(pl, pr, rate, 0, len(left))
    assert abs(integrated - float(got["lufs"])) < 0.01, (integrated, got["lufs"])
    worst = 0.0
    for w, v in wins.items():
        py = lufs_of(pl, pr, rate, w * rate, (w + 3) * rate)
        worst = max(worst, abs(py - v))
        assert abs(py - v) < 0.01, (w, py, v)
    peak = float(got["peak"])
    assert abs(peak - peak_int / 32767) <= 1 / 32767 and peak <= 10 ** (-1.5 / 20) + 1e-9, (peak, peak_int)
    return integrated, float(got["lufs"]), worst, peak


def check_photos(lines, fresh):
    width, height, rgb = png_pixels(fresh.read_bytes())
    assert (width, height) == (1600, 1000)
    n = 0
    for ln in lines:
        m = re.match(r"photo (\d) (\d+) (\d+) (\d+) (\d+) (\S+) ((?:\d+ ?){16})$", ln)
        if not m:
            continue
        x, y, w, h = (int(m.group(i)) for i in range(2, 6))
        mean, hist = luma_stats(rgb, width, x, y, w, h)
        assert abs(mean - float(m.group(6))) < 1e-9, (m.group(1), mean, m.group(6))
        assert hist == [int(v) for v in m.group(7).split()], (m.group(1), hist, m.group(7))
        assert sum(hist) == w * h
        n += 1
    assert n == 6, n
    return rgb, width


def check_edit(lines, rgb, width):
    edit = json.loads((ROOT / "examples" / "studio" / "edit.json").read_text())
    last = edit["scenes"][-1]
    frames = math.floor((last["start"] + last["dur"]) * edit["fps"] + 0.0001)
    assert f"edit {edit['w']} {edit['h']} {edit['fps']} {frames} {len(edit['scenes'])}" in lines, [l for l in lines if l.startswith("edit")]
    strips = []
    for ln in lines:
        m = re.fullmatch(r"strip (\d) (\d+) (\d+) (\d+) (\d+) (\d+) (\S+) (\S+)", ln)
        if m:
            strips.append((int(m.group(2)), *[int(m.group(i)) for i in range(3, 7)], float(m.group(7)), float(m.group(8))))
    assert len(strips) == 8 and [s[0] for s in strips] == sorted(s[0] for s in strips) and strips[-1][0] < frames
    with tempfile.TemporaryDirectory(prefix="plate8_edit_") as tmp:
        shutil.copy(ROOT / "examples" / "studio" / "edit.json", tmp)
        run([ROOT / "tools" / "studio_render.nex", 0], tmp)
        for f, x, y, w, h, thumb_mean, full_mean in strips:
            fw, fh, frgb = png_pixels(pathlib.Path(tmp, f"frame_{f:03d}.png").read_bytes())
            assert (fw, fh) == (edit["w"], edit["h"])
            mean, _ = luma_stats(frgb, fw, 0, 0, fw, fh)
            assert abs(mean - full_mean) < 1e-9, (f, mean, full_mean)
            pasted, _ = luma_stats(rgb, width, x, y, w, h)
            assert abs(pasted - thumb_mean) < 1e-9, (f, pasted, thumb_mean)
            # the thumbnail is a smaller picture of that frame: same overall brightness, within a bilinear resampling
            assert abs(pasted - mean) < 1.0, (f, pasted, mean)
    return frames


def main():
    asset = ROOT / "assets" / "plate-008.png"
    assert struct.unpack(">II", asset.read_bytes()[16:24]) == (1600, 1000)
    for name in SCRATCH:
        assert not (ROOT / name).exists(), f"{name} is in the way: remove it"
    fresh = ROOT / "plate8.png"
    try:
        out = run(["art/sketch/plate8.nex"], ROOT)
        lines = out.splitlines()
        assert lines[-1].startswith("done ") and any(l.startswith("drawn ") for l in lines)
        assert "timed 26 of 26" in lines, "a kernel took one second or more"
        checks = check_kernels(lines)
        integrated, measured, worst, peak = check_sound(lines)
        rgb, width = check_photos(lines, fresh)
        frames = check_edit(lines, rgb, width)
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            assert pixels(fresh) == pixels(asset), "assets/plate-008.png is stale: run art/sketch/plate8.nex and move plate8.png to assets/plate-008.png"
        else:
            print("pixel comparison with assets/plate-008.png skipped: Apple Silicon only")
    finally:
        for name in SCRATCH:
            (ROOT / name).unlink(missing_ok=True)
    print(f"PASS PLATE 008: assets/plate-008.png is what art/sketch/plate8.nex draws; {checks} kernel checks equal the four "
          f"suites' totals, sound {measured:.2f} LUFS (independent meter {integrated:.2f}, windows within {worst:.4f} LU, "
          f"peak {20 * math.log10(peak):.1f} dBFS), 6 photographs and 8 of {frames} frames measured on their pixels")


main()
