"""Exercise the kit like an agent, decode its pixels independently."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import wave
from film_test_io import read

if not __debug__:
    raise SystemExit("enable assertions")
kit = Path(sys.argv[1]).resolve()
assert hashlib.sha256((kit / "assets/david.nxm").read_bytes()).hexdigest() == "0d64a04ea342376bc0fabe5a7c236799c2428d0297dffb19e6839d38ce8a5178"


def run(prompt, mode="plan", reject=False):
    p = subprocess.run(["sh", "david.sh", mode, "256", prompt],
                       cwd=kit, text=True, capture_output=True, timeout=240)
    if reject:
        assert p.returncode and not p.stdout, prompt
        return
    assert not p.returncode, p.stderr
    obj = json.loads(p.stdout)
    job = kit / obj["job"]
    assert obj["plan"] == json.loads((job / "plan.json").read_text())
    if mode == "plan":
        assert not list(job.glob("*.png"))
        return obj["plan"]
    return job


es = "Un video del David, primer plano, luz desde la derecha, cámara hacia la izquierda"
en = "A video of David, close up, light from the right, orbit left"
assert run(es) == run(en) == dict(scene="david", width=256, height=144, frames=48,
                                  shot="close", key_deg=55, start_deg=-5, end_deg=-48)
assert run("Image of David, bust")["shot"] == "bust"
assert run("Video David, orbit right")["end_deg"] == -5
for bad in ("David", "Photo", "Image of David, orbit left", en + " orbit right",
            en + " light from the left", es + " con lluvia", es + " $(id)", "a"*513):
    run(bad, reject=True)
right = run("Foto del David, retrato, luz desde la derecha", "render")
left = run("Photo of David, portrait, light from the left", "render")
depth = read(right / "depth.png", 256, 320)
assert depth == read(left / "depth.png", 256, 320)
assert 0.45 < sum(x != 0 for x in depth) / len(depth) < 0.82
assert len(set(depth)) > 45
r = read(right / "frame_000.png", 256, 320)
l = read(left / "frame_000.png", 256, 320)
flat = read(right / "flat.png", 256, 320)
assert flat[::3] == flat[1::3] == flat[2::3]
assert sum(abs(x-y) for x,y in zip(r,l)) / len(r) > 25
assert sum(abs(x-y) for x,y in zip(r,flat)) / len(r) > 12
assert not (left / "scene.avi").exists()
print("PASS briefs, rejection, fixed depth and relighting", hashlib.sha256(r).hexdigest())
if "--still" not in sys.argv:
    clip = run(es, "render")
    assert len(list(clip.glob("frame_*.png"))) == 48
    frames = [read(clip / f"frame_{i:03}.png", 256, 144) for i in range(48)]
    assert len(set(frames)) == 48
    diff = [sum(abs(x-y) for x,y in zip(a,b))/len(a) for a,b in zip(frames,frames[1:])]
    assert max(diff) < 18 and diff[0] < diff[23] and diff[-1] < diff[23]
    with wave.open(str(clip / "resonance.wav")) as audio:
        assert (audio.getnchannels(), audio.getnframes(), audio.getframerate()) == (2,48000,24000)
        pcm = audio.readframes(48000)
        assert any(pcm) and pcm[::4] != pcm[2::4]
    avi = (clip / "scene.avi").read_bytes()
    assert avi[:4] == b"RIFF" and avi[8:12] == b"AVI " and pcm[:2000] in avi
    print("PASS motion, 48 frames, stereo, AVI", hashlib.sha256(avi).hexdigest())
