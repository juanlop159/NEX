"""PLATE 004 and the development atlas: graphite sheets drawn by NEX programs.

Apple Silicon only (the plate reads the Mach-O generations). `render.sh` builds
the seed compiler, nexvm and the Go-free cycle and has nexvm draw the sheet in
draft mode; the Go host must then draw exactly the same pixels from the same
files, and the generations must not differ.
"""
import hashlib
import os
import pathlib
import platform
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from nexvm_native import png_pixels  # noqa: E402


def pixels(path):
    """SHA-256 of the decoded RGB pixels (Go filters scanlines, nexvm stores them)."""
    width, height, rgb = png_pixels(path.read_bytes())
    return hashlib.sha256(struct.pack(">II", width, height) + rgb).hexdigest()


def size(path):
    return struct.unpack(">II", path.read_bytes()[16:24])


def main():
    assert size(ROOT / "assets" / "plate-004.png") == (1600, 1000)
    # The atlas sheet grows with the register; 1600 x 1300 holds 45 gates.
    width, height = size(ROOT / "assets" / "atlas.png")
    assert width >= 1600 and height >= 1300, (width, height)
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        print("PASS PLATE 004 asset well-formed (regeneration needs Apple Silicon)")
        return
    nex = ROOT / "bin" / "nex-darwin-arm64"
    env = dict(os.environ, NEX_NO_UPDATE="1", NEX=str(nex))
    # The atlas must be exactly what the program draws from the current register.
    r = subprocess.run([str(nex), "run", "art/sketch/atlas.nex"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stderr
    fresh = ROOT / "atlas.png"
    try:
        assert pixels(fresh) == pixels(ROOT / "assets" / "atlas.png"), "assets/atlas.png is stale: run art/sketch/atlas.nex and move atlas.png to assets/"
    finally:
        fresh.unlink()
    print("PASS atlas: assets/atlas.png is what art/sketch/atlas.nex draws from roadmap.json (" + r.stdout.splitlines()[0] + ")")
    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(os.path.realpath(tmp))
        r = subprocess.run(["sh", str(ROOT / "art" / "sketch" / "render.sh"), str(work), "1"], env=env, capture_output=True, text=True, timeout=3600)
        assert r.returncode == 0, r.stdout + r.stderr
        lines = r.stdout.splitlines()
        assert lines[0].endswith("differing 0") and lines[1] == "loop closes 1", lines[:3]
        cycle = work / "cycle"
        by_vm = pixels(cycle / "sketch.png")
        (cycle / "sketch.png").unlink()
        r = subprocess.run([str(nex), "run", str(ROOT / "art" / "sketch" / "sketch.nex"), "1"], cwd=cycle, env=env, capture_output=True, text=True, timeout=1800)
        assert r.returncode == 0, r.stderr
        assert pixels(cycle / "sketch.png") == by_vm
    print("PASS PLATE 004: three identical generations, a closed loop, and the Go host and nexvm draw the same pixels")


if __name__ == "__main__":
    sys.exit(main())
