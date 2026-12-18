"""Check geometry and visible part IDs independently of the renderer."""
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


def job(text, mode="render", seed=17, bad=False):
    p = subprocess.run(["sh", "atelier.sh", mode, "192", text, str(seed)],
                       cwd=kit, capture_output=True, text=True, timeout=180)
    if bad:
        assert p.returncode and not p.stdout, text
        return
    assert not p.returncode, p.stderr
    obj = json.loads(p.stdout)
    path = kit / obj["job"]
    plan = obj["plan"]
    assert plan == json.loads((path / "plan.json").read_text())
    parts = json.loads((path / "geometry.json").read_text())
    assert len(parts) == plan["parts"] and all(len(v) == 11 for v in parts)
    if mode == "plan":
        assert not list(path.glob("*.png"))
        return plan, parts
    assert not list(path.glob("*.nxm"))
    w, h = plan["width"], plan["height"]
    rgb, ids, depth = [read(path / (name+".png"), w, h) for name in ("frame_000","parts","depth")]
    visible = {}
    for i, (r,g,b) in enumerate(zip(ids[::3],ids[1::3],ids[2::3])):
        key = 256*r + g
        assert b in (0,255) and 0 <= key <= len(parts)
        assert bool(b) == bool(key) == bool(depth[3*i])
        if key:
            visible.setdefault(key-1, []).append(i % w)
    return plan, parts, visible, depth, rgb, path


lisa = "Imagen de la Mona Lisa, vestido jade, atardecer"
supper = "Imagen de La última cena con túnica roja, noche"
gallery = "Imagen de galería, noche, columna de marfil a la izquierda, hélice de oro al centro grande y jarrón de jade a la derecha"
eng = "Image of the gallery, night, ivory column on the left and a large gold helix in the center and a jade vase on the right"
assert job(gallery,"plan") == job(eng,"plan")
for text in ("image", "Mona Lisa", "image gallery", "image gallery, gold left",
             "image gallery, vase left", "image gallery, gold vase left and blue ring left",
             lisa+" y vestido rojo", supper+" sin mesa", "image Mona Lisa, red robe",
             "image gallery, cube blue high large right", lisa+" orbit right",
             "image gallery, sphere red jade center", gallery+" $(id)", "x"*513):
    job(text, "plan", bad=True)
for prompt, count, height in [(lisa,1,240),(supper,13,108)]:
    plan, parts, ids, depth, image, path = job(prompt)
    faces = [i for i,v in enumerate(parts) if v[0] == 4]
    assert plan["height"] == height and len(faces) == count
    assert all(len(ids.get(i,[])) >= 10 for i in faces)
    assert not (path/"scene.avi").exists()
    other = job(prompt+", luz desde la derecha")
    assert parts == other[1] and depth == other[3] and ids == other[2]
    assert sum(abs(a-b) for a,b in zip(image,other[4])) / len(image) > 6
    print(plan["scene"],len(parts),len(faces),hashlib.sha256(image).hexdigest())
plan, parts, ids, depth, image, _ = job(gallery)
assert [p[0] for p in parts] == [6]*5 + [0]*40 + [3]
assert max(ids[0]) < 64 and min(ids[45]) > 128
assert all(64 < x < 128 for i in range(5,45) for x in ids.get(i,[]))
change = job(gallery.replace("jade","azul"))
assert depth == change[3] and image != change[4] and parts[:-1] == change[1][:-1]
assert all(image[3*i:3*i+3] == change[4][3*i:3*i+3] for i in range(len(image)//3) if i%192 < 128)
other = job(gallery, seed=19)
assert other[3] == depth and other[4] != image
print("gallery",hashlib.sha256(image).hexdigest())
if "--still" not in sys.argv:
    *_, clip = job("Video de galería, cubo de oro al centro y aro de jade a la derecha, cámara hacia la derecha")
    frames = [read(clip/f"frame_{i:03}.png",192,108) for i in range(48)]
    assert len(set(frames)) == 48
    with wave.open(str(clip/"resonance.wav")) as audio:
        assert (audio.getnchannels(),audio.getnframes(),audio.getframerate()) == (2,48000,24000)
        pcm = audio.readframes(48000)
        assert any(pcm) and pcm[::4] != pcm[2::4]
    avi = (clip/"scene.avi").read_bytes()
    assert avi[:4]==b"RIFF" and avi[8:12]==b"AVI " and pcm[:2000] in avi
    print("motion",hashlib.sha256(avi).hexdigest())
