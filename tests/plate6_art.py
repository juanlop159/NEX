"""PLATE 006: the sheet must be exactly what art/sketch/plate6.nex draws today.

The program reads the unit declarations and the refusal fixtures and compiles two real programs with
core/compiler.nex, so a changed compiler changes the picture. Apple Silicon only for the pixel comparison; the
measurements it prints are checked on every platform.
"""
import hashlib
import os
import pathlib
import platform
import struct
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from nexvm_native import png_pixels  # noqa: E402


def pixels(path):
    width, height, rgb = png_pixels(path.read_bytes())
    return hashlib.sha256(struct.pack(">II", width, height) + rgb).hexdigest()


def main():
    asset = ROOT / "assets" / "plate-006.png"
    assert struct.unpack(">II", asset.read_bytes()[16:24]) == (1600, 1000)
    nex = ROOT / ("bin/nex-darwin-arm64" if platform.system() == "Darwin" else "bin/nex-linux-amd64")
    env = dict(os.environ, NEX_NO_UPDATE="1")
    r = subprocess.run([str(nex), "run", "art/sketch/plate6.nex"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stderr
    out = r.stdout.splitlines()
    assert out[0] == "units 15 declared" and out[1].startswith("erasure 1 "), "typed and unannotated programs must compile to the same bytecode: " + out[1]
    assert out[2] == "cards 6", out[2]
    fresh = ROOT / "plate6.png"
    try:
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            assert pixels(fresh) == pixels(asset), "assets/plate-006.png is stale: run art/sketch/plate6.nex and move plate6.png to assets/plate-006.png"
    finally:
        fresh.unlink()
    print("PASS PLATE 006: assets/plate-006.png is what art/sketch/plate6.nex draws; " + out[1])


main()
