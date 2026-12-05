"""IGNITION 004: the cover is drawn from the real seed-compiler binaries.

Runs on Apple Silicon (the plate reads the Mach-O generations). Checks that
the three generations do not differ, that two renders are pixel-identical,
and that the committed assets are well-formed PNGs of the documented size.
"""
import hashlib
import os
import pathlib
import platform
import struct
import subprocess
import sys
import tempfile
import zlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
ART = ROOT / "art" / "ignition" / "ignition.nex"


def size(path):
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    return struct.unpack(">II", data[16:24])


def pixels(path):
    data, i, idat = path.read_bytes(), 8, b""
    while i < len(data):
        n, kind = struct.unpack(">I4s", data[i:i + 8])
        if kind == b"IDAT":
            idat += data[i + 8:i + 8 + n]
        i += 12 + n
    return hashlib.sha256(zlib.decompress(idat)).hexdigest()


def main():
    assert size(ROOT / "assets" / "ignition.png") == (1600, 800)
    assert size(ROOT / "assets" / "ignition-social.png") == (1280, 640)
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        print("PASS IGNITION assets well-formed (regeneration needs the Mach-O generations: Apple Silicon only)")
        return
    nex = ROOT / "bin" / "nex-darwin-arm64"
    env = dict(os.environ, NEX_NO_UPDATE="1", NEX=str(nex))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["sh", str(ROOT / "bootstrap" / "bootstrap.sh"), "macos", tmp], check=True, env=env, capture_output=True)
        runs = []
        for _ in range(2):
            r = subprocess.run([str(nex), "run", str(ART), "640", "1"], cwd=tmp, env=env, capture_output=True, text=True, timeout=900)
            assert r.returncode == 0, r.stderr
            assert "differing 0" in r.stdout.splitlines()[0], r.stdout
            runs.append(pixels(pathlib.Path(tmp) / "ignition-social.png"))
        assert runs[0] == runs[1]
    print("PASS IGNITION renders deterministically from three identical compiler generations")


if __name__ == "__main__":
    sys.exit(main())
