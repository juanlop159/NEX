#!/usr/bin/env python3
"""Timeline tool: bad edits are refused with a clear message, good ones render
deterministically at the size the file asks for.
Needs the studio kernels (the 0.0.14 host)."""
import hashlib, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEX = os.environ.get("NEX") or str(ROOT / "bin" / ("nex-darwin-arm64" if sys.platform == "darwin" else "nex-linux-amd64"))
TOOL = ROOT / "tools" / "studio_render.nex"
GOOD = json.loads((ROOT / "examples" / "studio" / "edit.json").read_text())

def run(d, arg, edit):
    (d / "edit.json").write_text(edit if isinstance(edit, str) else json.dumps(edit))
    return subprocess.run([NEX, "run", str(TOOL), str(arg)], cwd=d, capture_output=True, text=True,
                          env={**os.environ, "NEX_NO_UPDATE": "1"})

def mutate(fn):
    e = json.loads(json.dumps(GOOD)); fn(e); return e

BAD = [
    ("unknown clip kind", mutate(lambda e: e["scenes"][0]["clips"][0].update(kind="video")), "unknown clip kind"),
    ("bad colour", mutate(lambda e: e["scenes"][0]["clips"][0].update(c0="red")), "colours are #rrggbb"),
    ("bad colour digit", mutate(lambda e: e["scenes"][0]["clips"][0].update(c0="#12345g")), "bad colour digit"),
    ("scene gap", mutate(lambda e: e["scenes"][1].update(start=3.2)), "scene starts where the previous one ends"),
    ("scene overlap without transition", mutate(lambda e: (e["scenes"][0].pop("transition"), e["scenes"][1].update(start=1.0))), "scene starts where the previous one ends"),
    ("transition longer than its scene", mutate(lambda e: e["scenes"][0]["transition"].update(dur=9, kind="wipe")), "cannot be longer"),
    ("last scene with a transition", mutate(lambda e: e["scenes"][1].update(transition={"kind": "fade", "dur": 0.3})), "last scene cannot have a transition"),
    ("unknown transition", mutate(lambda e: e["scenes"][0]["transition"].update(kind="spin")), "unknown transition kind"),
    ("first scene not at zero", mutate(lambda e: e["scenes"][0].update(start=1)), "first scene starts at 0"),
    ("fractional size", mutate(lambda e: e.update(w=270.5)), "whole numbers"),
    ("size out of range", mutate(lambda e: e.update(w=5000)), "bad value for w"),
    ("no scenes", mutate(lambda e: e.update(scenes=[])), "1 to 200 scenes"),
    ("text without text", mutate(lambda e: e["scenes"][1]["clips"][1].pop("text")), "missing key text"),
    ("non-numeric duration", mutate(lambda e: e["scenes"][0].update(dur="long")), "bad value for dur"),
    ("missing image file", mutate(lambda e: e["scenes"][0]["clips"].append({"kind": "image", "path": "nope.png"})), "no such file"),
    ("not json", "{not json", "json"),
]

def png_size(p):
    b = p.read_bytes(); assert b[:8] == b"\x89PNG\r\n\x1a\n"
    return int.from_bytes(b[16:20], "big"), int.from_bytes(b[20:24], "big")

def main():
    d = Path(tempfile.mkdtemp(prefix="timeline_"))
    try:
        for name, edit, msg in BAD:
            r = run(d, 1, edit)
            assert r.returncode != 0 and msg in (r.stderr + r.stdout), (name, r.returncode, r.stderr)
        print(f"timeline check: {len(BAD)} bad edits refused with their message")
        r = run(d, -1, GOOD); assert r.returncode == 0 and r.stdout.strip() == "54 frames", r.stdout + r.stderr
        hashes = []
        for _ in range(2):
            for f in d.glob("frame_*.png"): f.unlink()
            r = run(d, 30, GOOD); assert r.returncode == 0, r.stderr
            assert png_size(d / "frame_029.png") == (270, 480)
            hashes.append(hashlib.sha256((d / "frame_029.png").read_bytes()).hexdigest())
        assert hashes[0] == hashes[1], "the same edit must give the same bytes"
        r = run(d, 55, GOOD); assert r.returncode != 0 and "no such frame" in r.stderr
        print("timeline check: frame 30 is 270x480 and byte-identical across runs; a frame past the end is refused")
    finally:
        shutil.rmtree(d, ignore_errors=True)

main()
