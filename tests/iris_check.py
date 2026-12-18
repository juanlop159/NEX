"""Run in a disposable portable kit. Check rendered pixels independently of the brief."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import wave

from film_test_io import read

kit = Path(sys.argv[1]).resolve()


def job(color, motion, seed=731, mode="clip"):
    result = subprocess.check_output(["sh", "iris.sh", mode, "320", str(seed), color, motion],
                                     cwd=kit, timeout=120)
    brief = json.loads(result)
    path = kit / brief["job"]
    assert json.loads((path / "brief.json").read_text()) == brief
    assert brief == dict(job=brief["job"], width=320, frames=48 if mode=="clip" else 1,
                         seed=seed, palette=color, motion=motion)
    return path


def check_pixels(rgb, color):
    # The central horizontal strip avoids both reflected light sources.
    radii = []
    balance = 0
    for y in range(85, 95):
        line = rgb[960*y:960*(y+1)]
        for side in [-1, 1]:
            half = [line[3*(160+side*i):3*(160+side*i)+3] for i in range(160)]
            radii.append(next(i for i,p in enumerate(half) if sum(p)>55))
            balance += sum(p[0]-p[2] for p in half[110:145])
    assert balance < -5000 if color=="teal" else balance > 5000
    return statistics.median(radii)


def inspect(path, color, reverse):
    frames = sorted(path.glob("frame_*.png"))
    assert len(frames)==48
    radii = []
    for i, frame in enumerate(frames):
        r = check_pixels(read(frame,320,180), color)
        # Independent target envelope in pixel units for this camera.
        pulse = (1-math.cos(math.tau*i/48))/2
        if reverse:
            pulse = 1-pulse
        assert abs(r-(58-23*pulse)) <= 4, (i,r)
        radii.append(r)
    assert max(abs(radii[i]-radii[i-1]) for i in range(48)) <= 4
    audio = path/"resonance.wav"
    with wave.open(str(audio)) as stream:
        assert (stream.getnchannels(),stream.getframerate(),stream.getnframes())==(2,24000,48000)
        pcm = struct.unpack("<96000h", stream.readframes(48000))
        start = sum(x*x for x in pcm[:8000])
        middle = sum(x*x for x in pcm[44000:52000])
        assert start>3*middle if reverse else middle>3*start
    avi = (path/"iris.avi").read_bytes()
    assert avi[8:12]==b"AVI "
    print(color, reverse, min(radii), max(radii), hashlib.sha256(avi).hexdigest(), flush=True)
    return [f.read_bytes() for f in frames], audio.read_bytes()


for bad in ["clip 161 731 teal contract", "clip 320 0 teal contract",
            "clip 320 731 violet contract", "clip 320 731 teal stop"]:
    assert subprocess.run(["sh","iris.sh",*bad.split()],cwd=kit).returncode==2
original, sound = inspect(job("teal","contract"),"teal",False)
warm, sound2 = inspect(job("amber","contract"),"amber",False)
reverse, sound3 = inspect(job("teal","expand"),"teal",True)
assert sound==sound2 and sound!=sound3
assert all(a!=b for a,b in zip(original,warm))
assert original[0]==reverse[24] and original[24]==reverse[0]
assert (job("teal","contract",mode="still")/"frame_000.png").read_bytes()==original[0]
assert (job("teal","contract",732,"still")/"frame_000.png").read_bytes()!=original[0]
print("PASS iris motion, palette, seed, synchronization and replay")
