"""PLATE 005: the sheet must be exactly what art/sketch/plate5.nex draws today.

The program runs the real resolver, packer and SHA-256 and draws what they print, so a
changed algorithm changes the picture. Apple Silicon only for the pixel comparison; the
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
    asset = ROOT / "assets" / "plate-005.png"
    assert struct.unpack(">II", asset.read_bytes()[16:24]) == (1600, 1000)
    nex = ROOT / ("bin/nex-darwin-arm64" if platform.system() == "Darwin" else "bin/nex-linux-amd64")
    env = dict(os.environ, NEX_NO_UPDATE="1")
    r = subprocess.run([str(nex), "run", "art/sketch/plate5.nex"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stderr
    out = r.stdout.splitlines()
    assert out[0] == "resolved 4 packages" and out[1] == "registry versions 8", out[:2]
    assert out[2].endswith("differing 0"), "the two packing orders must give the same bytes: " + out[2]
    assert int(out[4].split()[-1]) >= 40, "one changed byte must change most of the hash: " + out[4]
    fresh = ROOT / "plate5.png"
    try:
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            assert pixels(fresh) == pixels(asset), "assets/plate-005.png is stale: run art/sketch/plate5.nex and move plate5.png to assets/plate-005.png"
    finally:
        fresh.unlink()
    print("PASS PLATE 005: assets/plate-005.png is what art/sketch/plate5.nex draws; " + out[2].replace("archive bytes ", "archive ") + "; " + out[4])


main()
