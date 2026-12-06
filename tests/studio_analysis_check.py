#!/usr/bin/env python3
"""Independent check of the audio analysis kernels.

 * Bands: numpy computes the same Hann-windowed 2048-point spectrum on random
   audio; the dB values must agree to 1e-6.
 * Envelope: RMS in dB computed by numpy.
 * Onsets: the soundtrack of the demo reel has two hits at 3.75 s and 6.75 s;
   both must be found (within 0.12 s) and nothing else.
"""
import math, os, random, shutil, struct, subprocess, sys, tempfile, wave
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NEX = os.environ.get("NEX") or str(ROOT / "bin" / ("nex-darwin-arm64" if sys.platform == "darwin" else "nex-linux-amd64"))
ENV = {**os.environ, "NEX_NO_UPDATE": "1"}

def run(d, script, *args):
    r = subprocess.run([NEX, "run", str(script), *map(str, args)], cwd=d, capture_output=True, text=True, env=ENV)
    assert r.returncode == 0, r.stderr
    return [float(x) for x in r.stdout.split()]

def read_wav(p):
    with wave.open(str(p), "rb") as w:
        rate, n = w.getframerate(), w.getnframes(); raw = w.readframes(n)
    v = np.array(struct.unpack("<" + "h" * (n * 2), raw), dtype=float) / 32768
    return rate, v[0::2], v[1::2]

def main():
    d = Path(tempfile.mkdtemp(prefix="studio_analysis_"))
    try:
        io = ROOT / "tests" / "studio_analysis_io.nex"
        rnd = random.Random(8); rate = 44100; n = rate * 2
        t = np.arange(n) / rate
        l = 0.4 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 3000 * t) + np.array([0.05 * rnd.uniform(-1, 1) for _ in range(n)])
        r = 0.3 * np.sin(2 * np.pi * 220 * t) + np.array([0.05 * rnd.uniform(-1, 1) for _ in range(n)])
        with wave.open(str(d / "in.wav"), "wb") as w:
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(rate)
            w.writeframes(b"".join(struct.pack("<hh", round(a * 32767), round(b * 32767)) for a, b in zip(l, r)))
        rate, L, R = read_wav(d / "in.wav"); mono = (L + R) / 2
        # bands
        mine = np.array(run(d, io, 0)); nb, hop, N = 8, 512, 2048
        win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)
        hi = min(16000, 0.45 * rate); edges = 40 * (hi / 40) ** (np.arange(nb + 1) / nb)
        freqs = np.arange(N // 2) * rate / N; frames = (len(mono) - N) // hop + 1; ref = []
        for f in range(frames):
            mag = np.abs(np.fft.rfft(mono[f * hop:f * hop + N] * win))[:N // 2] / (N / 4)
            for b in range(nb):
                sel = (freqs >= edges[b]) & (freqs < edges[b + 1]) & (np.arange(N // 2) >= 1)
                ref.append(10 * math.log10(float(np.sum(mag[sel] ** 2)) + 1e-12))
        ref = np.array(ref); assert len(mine) == len(ref), (len(mine), len(ref))
        assert np.max(np.abs(mine - ref)) < 1e-6, np.max(np.abs(mine - ref))
        print(f"bands: {len(ref)} values match numpy to {np.max(np.abs(mine - ref)):.1e} dB")
        # envelope
        env = np.array(run(d, io, 2)); h = 480; cnt = len(L) // h; ref = []
        for i in range(cnt):
            s0, s1 = i * h, min(len(L), i * h + 2 * h)
            e = (np.sum(L[s0:s1] ** 2) + np.sum(R[s0:s1] ** 2)) / (2 * (s1 - s0))
            ref.append(10 * math.log10(e + 1e-12))
        assert len(env) == len(ref) and np.max(np.abs(env - np.array(ref))) < 1e-6
        print(f"envelope: {len(ref)} values match numpy")
        # onsets of the real soundtrack
        reel = ROOT / "art" / "studio" / "reel.nex"
        r = subprocess.run([NEX, "run", str(reel), "-1"], cwd=d, capture_output=True, text=True, env=ENV)
        assert r.returncode == 0, r.stderr
        shutil.move(d / "resonance.wav", d / "in.wav")
        found = run(d, io, 1)
        want = [3.75, 6.75]
        ok = [any(abs(f - w) < 0.12 for f in found) for w in want]
        extra = [f for f in found if not any(abs(f - w) < 0.12 for w in want)]
        print(f"onsets in the reel's soundtrack: {[round(f, 3) for f in found]}")
        assert all(ok) and not extra, (found, extra)
        print("studio analysis check: ok")
    finally:
        shutil.rmtree(d, ignore_errors=True)

main()
