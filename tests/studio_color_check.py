#!/usr/bin/env python3
"""Colour: the 3D LUT against ffmpeg's lut3d (trilinear), and the .cube reader's refusals.
A 17-point look with cross-channel terms is applied by NEX and by ffmpeg to a
test image; they must agree within 1 level of 255 (8-bit rounding)."""
import math, os, random, shutil, struct, subprocess, sys, tempfile, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEX = os.environ.get("NEX") or str(ROOT / "bin" / ("nex-darwin-arm64" if sys.platform == "darwin" else "nex-linux-amd64"))
DRV = ROOT / "tests" / "studio_color_io.nex"
ENV = {**os.environ, "NEX_NO_UPDATE": "1"}

def write_png(path, w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb[y * w * 3:(y + 1) * w * 3]) for y in range(h))
    def chunk(t, d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))

def read_png(path):
    d = path.read_bytes(); p = 8; idat = b""; w = h = ct = 0
    while p < len(d):
        n = struct.unpack(">I", d[p:p + 4])[0]; t = d[p + 4:p + 8]; body = d[p + 8:p + 8 + n]
        if t == b"IHDR": w, h, _, ct = struct.unpack(">IIBB", body[:10])
        if t == b"IDAT": idat += body
        p += 12 + n
    raw = zlib.decompress(idat); bpp = {2: 3, 6: 4}[ct]; stride = w * bpp; out = bytearray(); prev = bytearray(stride)
    for y in range(h):
        f = raw[y * (stride + 1)]; line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a = line[i - bpp] if i >= bpp else 0; b = prev[i]; c = prev[i - bpp] if i >= bpp else 0
            if f == 1: line[i] = (line[i] + a) & 255
            elif f == 2: line[i] = (line[i] + b) & 255
            elif f == 3: line[i] = (line[i] + (a + b) // 2) & 255
            elif f == 4:
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        out += line; prev = line
    return w, h, [out[i] for i in range(len(out)) if bpp == 3 or i % 4 != 3]

def cube(n):
    lines = ["TITLE \"check\"", f"LUT_3D_SIZE {n}"]
    for b in range(n):
        for g in range(n):
            for r in range(n):
                x, y, z = r / (n - 1), g / (n - 1), b / (n - 1)
                lines.append("%.6f %.6f %.6f" % (min(1, max(0, 0.9 * x ** 0.8 + 0.12 * z - 0.02)),
                                                  min(1, max(0, y ** 1.2 * 0.95 + 0.08 * x * z)),
                                                  min(1, max(0, 0.5 * z + 0.4 * y ** 0.7 + 0.1 * x))))
    return "\n".join(lines) + "\n"

def run(d):
    return subprocess.run([NEX, "run", str(DRV)], cwd=d, capture_output=True, text=True, env=ENV)

def main():
    d = Path(tempfile.mkdtemp(prefix="studio_color_"))
    try:
        w, h = 64, 48; rnd = random.Random(3)
        rgb = []
        for y in range(h):
            for x in range(w):
                rgb += [min(255, int(x * 4 + rnd.randint(0, 6))), min(255, int(y * 5 + rnd.randint(0, 6))), min(255, int((x + y) * 2 + rnd.randint(0, 40)))]
        write_png(d / "in.png", w, h, rgb)
        (d / "look.cube").write_text(cube(17))
        r = run(d); assert r.returncode == 0, r.stderr
        f = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(d / "in.png"), "-vf", "lut3d=file=look.cube:interp=trilinear", "-pix_fmt", "rgb24", str(d / "ff.png")],
                           cwd=d, capture_output=True, text=True)
        assert f.returncode == 0, f.stderr
        _, _, mine = read_png(d / "out.png"); _, _, ref = read_png(d / "ff.png")
        worst = max(abs(a - b) for a, b in zip(mine, ref)); mean = sum(abs(a - b) for a, b in zip(mine, ref)) / len(ref)
        print(f"lut: 17-point look on {w}x{h}: worst difference to ffmpeg lut3d {worst} level(s), mean {mean:.3f}")
        assert worst <= 1, "LUT disagrees with ffmpeg"
        # the .cube reader refuses what it cannot read faithfully
        bad = {
            "1D LUT": "LUT_1D_SIZE 4\n0 0 0\n1 1 1\n",
            "too few entries": "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n",
            "too many entries": "LUT_3D_SIZE 2\n" + "0 0 0\n" * 9,
            "no size": "0 0 0\n",
            "bad number": "LUT_3D_SIZE 2\n" + "0 0 x\n" * 8,
            "size too big": "LUT_3D_SIZE 500\n0 0 0\n",
            "size too small": "LUT_3D_SIZE 1\n0 0 0\n",
            "wrong domain": "LUT_3D_SIZE 2\nDOMAIN_MAX 2 2 2\n" + "0 0 0\n" * 8,
            "four columns": "LUT_3D_SIZE 2\n" + "0 0 0 0\n" * 8,
        }
        for name, text in bad.items():
            (d / "look.cube").write_text(text)
            r = run(d); assert r.returncode != 0 and "lut_read_cube" in r.stderr, (name, r.stderr)
        print(f"cube reader: {len(bad)} malformed files refused")
        (d / "look.cube").write_text("# comment\nTITLE \"x\"\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\nLUT_3D_SIZE 2\n" + "".join(f"{r} {g} {b}\n" for b in (0, 1) for g in (0, 1) for r in (0, 1)))
        r = run(d); assert r.returncode == 0, r.stderr
        _, _, ident = read_png(d / "out.png")
        assert max(abs(a - b) for a, b in zip(ident, rgb)) <= 1, "an identity .cube must not change the picture"
        print("cube reader: comments, TITLE and the 0..1 domain lines are accepted; an identity cube leaves the picture alone")
    finally:
        shutil.rmtree(d, ignore_errors=True)

main()
