#!/usr/bin/env python3
"""Independent check of the audio kernels.

 * LUFS: pink-ish programme material is measured by NEX (`audio_lufs`) and by
   ffmpeg's ebur128 filter; they must agree within 0.1 LU.
 * Filters: sine tones are run through `audio_biquad` and the steady-state gain
   is compared with the analytic RBJ magnitude response computed here.
 * Limiter: the written WAV is read back and its sample peak and a 16x
   band-limited (FFT) oversampled peak are checked against the ceiling.
"""
import math, os, random, re, shutil, struct, subprocess, sys, tempfile, wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEX = os.environ.get("NEX") or str(ROOT / "bin" / ("nex-darwin-arm64" if sys.platform == "darwin" else "nex-linux-amd64"))
DRV = ROOT / "tests" / "studio_audio_io.nex"
RATE = 44100

def write_wav(path, left, right):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(RATE)
        fr = bytearray()
        for a, b in zip(left, right):
            fr += struct.pack("<hh", max(-32768, min(32767, round(a * 32767))), max(-32768, min(32767, round(b * 32767))))
        w.writeframes(bytes(fr))

def read_wav(path):
    with wave.open(str(path), "rb") as w:
        n = w.getnframes(); raw = w.readframes(n)
    v = struct.unpack("<" + "h" * (n * 2), raw)
    return [x / 32768 for x in v[0::2]], [x / 32768 for x in v[1::2]]

def run(d, *args):
    r = subprocess.run([NEX, "run", str(DRV), *[str(a) for a in args]], cwd=d, capture_output=True, text=True,
                       env={**os.environ, "NEX_NO_UPDATE": "1"})
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()

def biquad_mag(kind, f0, q, g, f):
    w0 = 2 * math.pi * f0 / RATE; cw, sw = math.cos(w0), math.sin(w0); al = sw / (2 * q); A = 10 ** (g / 40)
    if kind == 0: b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]; a = [1 + al, -2 * cw, 1 - al]
    elif kind == 1: b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]; a = [1 + al, -2 * cw, 1 - al]
    elif kind == 2: b = [1 + al * A, -2 * cw, 1 - al * A]; a = [1 + al / A, -2 * cw, 1 - al / A]
    elif kind == 3:
        s = 2 * math.sqrt(A) * al
        b = [A * ((A + 1) - (A - 1) * cw + s), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - s)]
        a = [(A + 1) + (A - 1) * cw + s, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - s]
    else:
        s = 2 * math.sqrt(A) * al
        b = [A * ((A + 1) + (A - 1) * cw + s), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - s)]
        a = [(A + 1) - (A - 1) * cw + s, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - s]
    w = 2 * math.pi * f / RATE; z = complex(math.cos(w), math.sin(w)); zi = 1 / z
    return abs((b[0] + b[1] * zi + b[2] * zi * zi) / (a[0] + a[1] * zi + a[2] * zi * zi))

def main():
    d = Path(tempfile.mkdtemp(prefix="studio_audio_"))
    try:
        rnd = random.Random(5)
        # --- LUFS vs ffmpeg ebur128: bursts of coloured noise with silences and level changes
        n = RATE * 12; left = []; right = []; lp1 = lp2 = 0.0
        for i in range(n):
            amp = (0.3 if i < RATE * 4 else 0.08 if i < RATE * 8 else 0.18) * (0.0 if RATE * 5 < i < RATE * 5.6 else 1.0)
            x = rnd.uniform(-1, 1); lp1 += 0.1 * (x - lp1); lp2 += 0.02 * (x - lp2)
            left.append(amp * (lp1 * 2.5 + 0.2 * math.sin(2 * math.pi * 220 * i / RATE)))
            right.append(amp * (lp1 * 2.2 + lp2 * 3))
        write_wav(d / "in.wav", left, right)
        mine = float(run(d, 0, 0, 0, 0, 0))
        ff = subprocess.run(["ffmpeg", "-nostats", "-i", str(d / "in.wav"), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
        ref = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", ff)[-1])
        print(f"lufs: nex {mine:.2f}  ffmpeg ebur128 {ref:.2f}")
        assert abs(mine - ref) < 0.1, "LUFS disagrees with ffmpeg"
        # --- filters vs analytic response
        cases = [(0, 1000, 0.7071, 0), (1, 200, 0.7071, 0), (2, 2500, 1.2, 9), (2, 400, 0.8, -7), (3, 150, 0.7071, 6), (4, 6000, 0.7071, -5)]
        checked = 0
        for kind, f0, q, g in cases:
            for f in (f0 / 4, f0 / 1.5, f0, f0 * 1.5, f0 * 4):
                if f >= RATE / 2 * 0.9: continue
                tone = [0.25 * math.sin(2 * math.pi * f * i / RATE) for i in range(RATE)]
                write_wav(d / "in.wav", tone, tone)
                run(d, 1, f0, q, g, kind)
                out, _ = read_wav(d / "out.wav")
                seg = out[RATE // 2:]; rms = math.sqrt(sum(v * v for v in seg) / len(seg))
                gain = rms / (0.25 / math.sqrt(2)); want = biquad_mag(kind, f0, q, g, f)
                assert abs(20 * math.log10(gain) - 20 * math.log10(want)) < 0.05, (kind, f0, f, gain, want)
                checked += 1
        print(f"filters: {checked} tone/filter pairs match the analytic response within 0.05 dB")
        # --- limiter: true peak under the ceiling on hot programme material
        hot = [1.6 * math.sin(2 * math.pi * 997 * i / RATE + 0.3) + 0.9 * math.sin(2 * math.pi * 3150 * i / RATE) for i in range(RATE)]
        hot = [max(-1.0, min(1.0, v / 1.0)) for v in hot]
        write_wav(d / "in.wav", hot, hot)
        run(d, 2, 1.5, 0, -2, 0)
        out, _ = read_wav(d / "out.wav")
        ceil = 10 ** (-2 / 20)
        sp = max(abs(v) for v in out)
        try:
            import numpy as np
            x = np.array(out); up = 16; X = np.fft.rfft(x); Y = np.zeros(len(x) * up // 2 + 1, dtype=complex); Y[:len(X)] = X
            os_peak = float(np.max(np.abs(np.fft.irfft(Y, len(x) * up)))) * up
        except ImportError:
            sys.exit("numpy is required for the oversampled peak check")
        print(f"limiter: ceiling {ceil:.4f}  sample peak {sp:.4f}  16x peak {os_peak:.4f}")
        assert sp <= ceil + 1e-4 and os_peak <= ceil * 1.005, "limiter exceeded its ceiling"
        print("studio audio check: ok")
    finally:
        shutil.rmtree(d, ignore_errors=True)

main()
