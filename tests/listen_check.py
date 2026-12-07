#!/usr/bin/env python3
"""Independent check of LISTEN (tempo, metre, key, swing from sound).

 * Kernels: numpy computes the chroma (8192-point Hann spectrum, bins from C2 to
   C7 folded onto 12 classes) and the onset strength (flux) on random audio;
   the values must agree to 1e-9.
 * Refusals: every bad argument stops the program with a message.
 * Whole pieces: three pieces are synthesised HERE, with numpy, by a different
   instrument from the one NEX has (six harmonics, exponential decay), so the
   library is measured on sound it did not make. Tempo, metre, key and swing
   must come back as written.
"""
import math, os, random, shutil, struct, subprocess, sys, tempfile, wave
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NEX = os.environ.get("NEX") or str(ROOT / "bin" / ("nex-darwin-arm64" if sys.platform == "darwin" else "nex-linux-amd64"))
ENV = {**os.environ, "NEX_NO_UPDATE": "1"}
IO = ROOT / "tests" / "listen_io.nex"

def run(d, mode):
    return subprocess.run([NEX, "run", str(IO), str(mode)], cwd=d, capture_output=True, text=True, env=ENV)

def values(d, mode):
    r = run(d, mode); assert r.returncode == 0, r.stderr
    return np.array([float(x) for x in r.stdout.split()])

def write_wav(p, rate, l, r):
    with wave.open(str(p), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(rate)
        a = np.empty(len(l) * 2, dtype="<i2"); a[0::2] = np.round(np.clip(l, -1, 1) * 32767); a[1::2] = np.round(np.clip(r, -1, 1) * 32767)
        w.writeframes(a.tobytes())

def read_mono(p):
    with wave.open(str(p), "rb") as w:
        rate, n = w.getframerate(), w.getnframes(); raw = w.readframes(n)
    v = np.frombuffer(raw, dtype="<i2").astype(float) / 32768
    return rate, (v[0::2] + v[1::2]) / 2

def note(rate, freq, dur, amp):
    t = np.arange(int(rate * dur)) / rate
    x = sum(amp / h * np.sin(2 * np.pi * h * freq * t) for h in range(1, 7) if h * freq < rate / 2)
    return x * np.exp(-t / 0.35) * np.minimum(1, t / 0.004)

def midi(m): return 440 * 2 ** ((m - 69) / 12)

def piece(rate, bpm, beats, tonic, minor, swing):
    """Bass and a loud chord on the first beat, a soft chord on the others; I IV V I three times. With swing, an extra
    chord note two thirds of the way through every beat."""
    beat = 60 / bpm; bars = 12; out = np.zeros(int(rate * (bars * beats * beat + 1.5)))
    def add(x, at):
        i = int(round(at * rate)); out[i:i + len(x)] += x[:len(out) - i]
    third = 3 if minor else 4
    for b in range(bars):
        root, q = [(0, third), (5, third), (7, 4), (0, third)][b % 4]
        for k in range(beats):
            at = (b * beats + k) * beat
            if k == 0:
                add(note(rate, midi(36 + tonic + root), beat, 0.5), at)
            for iv in (0, q, 7):
                add(note(rate, midi(48 + tonic + root + iv), beat * 0.9, 0.3 if k == 0 else 0.12), at)
            if swing:
                add(note(rate, midi(60 + tonic + root + 7), beat * 0.3, 0.2), at + beat * 2 / 3)
    return out / max(1, np.max(np.abs(out)) / 0.9)

def survey(count, seed):
    """Not part of the pass/fail check: measures the library on `count` random pieces and prints
    how often each answer was right. Run with: python3 tests/listen_check.py --survey 60 2026"""
    d = Path(tempfile.mkdtemp(prefix="listen_survey_")); rnd = random.Random(seed)
    ok = {"tempo": 0, "tempo or its half/double": 0, "metre": 0, "key": 0, "key or its relative": 0, "swing": 0}; misses = []
    try:
        for i in range(count):
            bpm = rnd.randint(60, 180); beats = rnd.choice([2, 3, 4]); tonic = rnd.randrange(12); minor = rnd.random() < 0.5; swing = rnd.random() < 0.3
            x = piece(16000, bpm, beats, tonic, minor, swing); write_wav(d / "in.wav", 16000, x, x); a = values(d, 2)
            t = abs(a[0] - bpm) < 0.01 * bpm; th = t or abs(a[0] - bpm / 2) < 0.01 * bpm or abs(a[0] - bpm * 2) < 0.02 * bpm
            m = int(a[2]) == beats; k = int(a[4]) == tonic and bool(a[5]) == minor
            rel = k or (minor and int(a[4]) == (tonic + 3) % 12 and not a[5]) or (not minor and int(a[4]) == (tonic + 9) % 12 and a[5])
            sw = (abs(a[8] - 2 / 3) < 0.04 and a[9] > 0.2) if swing else a[9] < 0.1
            for name, v in zip(ok, (t, th, m, k, rel, sw)): ok[name] += bool(v)
            if not (t and m and k and sw): misses.append((bpm, beats, tonic, minor, swing, [round(float(v), 2) for v in a]))
        for name, v in ok.items(): print(f"{name}: {v} of {count}")
        for mi in misses: print("  miss:", mi)
    finally:
        shutil.rmtree(d, ignore_errors=True)

def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--survey": return survey(int(sys.argv[2]), int(sys.argv[3]))
    d = Path(tempfile.mkdtemp(prefix="listen_"))
    try:
        rnd = random.Random(21); rate = 22050; n = rate * 2; t = np.arange(n) / rate
        l = 0.3 * np.sin(2 * np.pi * 261.6 * t) + 0.2 * np.sin(2 * np.pi * 987 * t) + np.array([0.1 * rnd.uniform(-1, 1) for _ in range(n)])
        r = 0.25 * np.sin(2 * np.pi * 110 * t) * (t > 1) + np.array([0.05 * rnd.uniform(-1, 1) for _ in range(n)])
        write_wav(d / "in.wav", rate, l, r); rate, mono = read_mono(d / "in.wav")
        # chroma
        N, hop = 8192, 2048; win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)
        fr = np.arange(N // 2) * rate / N; lo, hi = midi(36), midi(96)
        ref = []
        for f in range((len(mono) - N) // hop + 1):
            mag = np.abs(np.fft.fft(mono[f * hop:f * hop + N] * win))[:N // 2] / (N / 4); c = [0.0] * 12
            for k in range(N // 2):
                if lo <= fr[k] < hi:
                    c[int(round(69 + 12 * math.log2(fr[k] / 440))) % 12] += mag[k] ** 2
            ref += c
        mine = values(d, 0); ref = np.array(ref); assert len(mine) == len(ref), (len(mine), len(ref))
        err = np.max(np.abs(mine - ref) / (np.abs(ref) + 1e-12)); assert err < 1e-9, err
        print(f"chroma: {len(ref)} values match numpy to {err:.1e} (relative)")
        # flux
        N, hop = 2048, 512; win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)
        kmax = int(min(N // 2 - 1, 8000 * N / rate)); prev = np.zeros(N // 2); ref = []
        for f in range((len(mono) - N) // hop + 1):
            lg = np.log1p(100 * np.abs(np.fft.fft(mono[f * hop:f * hop + N] * win))[:N // 2] / (N / 4))
            ref.append(float(np.sum(np.maximum(0, lg[1:kmax + 1] - prev[1:kmax + 1]))) if f else 0.0); prev = lg
        mine = values(d, 1); ref = np.array(ref); assert len(mine) == len(ref)
        err = np.max(np.abs(mine - ref)); assert err < 1e-9, err
        print(f"flux: {len(ref)} values match numpy to {err:.1e}")
        # refusals
        for mode in range(10, 19):
            r = run(d, mode)
            assert r.returncode != 0 and ("invalid" in r.stderr or "nonfinite" in r.stderr), (mode, r.returncode, r.stderr)
        print("refusals: 9 bad calls stopped with a message")
        # whole pieces made here, not by NEX
        names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        cases = [(96, 4, 2, 0, False), (144, 3, 4, 1, False), (110, 4, 10, 0, True), (126, 3, 7, 0, False), (84, 4, 11, 1, False)]
        for bpm, beats, tonic, minor, swing in cases:
            x = piece(16000, bpm, beats, tonic, minor, swing); write_wav(d / "in.wav", 16000, x, x)
            a = values(d, 2); got_key = f"{names[int(a[4])]} {'minor' if a[5] else 'major'}"
            want_key = f"{names[tonic]} {'minor' if minor else 'major'}"
            line = f"{bpm} bpm {beats}/4 {want_key}{' swung' if swing else ''}: read {a[0]:.1f} bpm, {int(a[2])} beats, {got_key}, swing {a[8]:.3f} (strength {a[9]:.2f})"
            print(line)
            assert abs(a[0] - bpm) < 0.01 * bpm, line
            assert int(a[2]) == beats, line
            assert got_key == want_key, line
            if swing: assert abs(a[8] - 2 / 3) < 0.04 and a[9] > 0.2, line
            else: assert a[9] < 0.1, line
        print("listen check: ok")
    finally:
        shutil.rmtree(d, ignore_errors=True)

main()
