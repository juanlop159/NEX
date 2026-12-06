#!/usr/bin/env python3
"""NEX TODAY film check: stills are rendered by the film program itself.

Checks, independent of the NEX code: PNG size 800x450, frames are not blank,
the same frame twice is byte-identical, different scenes differ, the ink
reveals over time (more dark pixels later in a scene), and the program
prints the measurements it draws. Run from the repository root.
"""
import hashlib, os, shutil, struct, subprocess, sys, tempfile, zlib

NEX = os.environ.get("NEX", "bin/nex-darwin-arm64" if sys.platform == "darwin" else "bin/nex-linux-amd64")
PROG = os.path.abspath("art/video/nex_today.nex")
ROOT = os.getcwd()

def render(n):
    env = dict(os.environ, NEX_NO_UPDATE="1")
    r = subprocess.run([NEX, "run", PROG, str(n)], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        sys.exit("render %d failed: %s" % (n, r.stderr[-300:]))
    path = os.path.join(ROOT, "frame_%03d.png" % (n - 1))
    data = open(path, "rb").read()
    os.remove(path)
    return data, r.stdout

def png_pixels(data):
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    pos, idat, w, h, ct = 8, b"", 0, 0, 0
    while pos < len(data):
        ln, = struct.unpack(">I", data[pos:pos + 4]); typ = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]
        if typ == b"IHDR": w, h, bd, ct = struct.unpack(">IIBB", body[:10]); assert bd == 8
        if typ == b"IDAT": idat += body
        pos += 12 + ln
    ch = {0: 1, 2: 3, 6: 4}[ct]
    raw = zlib.decompress(idat); stride = w * ch; rows = []; prev = bytearray(stride)
    for y in range(h):
        f = raw[y * (stride + 1)]; line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a = line[i - ch] if i >= ch else 0; b = prev[i]; c = prev[i - ch] if i >= ch else 0
            if f == 1: line[i] = (line[i] + a) & 255
            elif f == 2: line[i] = (line[i] + b) & 255
            elif f == 3: line[i] = (line[i] + (a + b) // 2) & 255
            elif f == 4:
                p = a + b - c; pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        rows.append(line); prev = line
    return w, h, ch, rows

def dark(rows, ch):
    return sum(1 for r in rows for i in range(0, len(r), ch) if r[i] < 110)

def main():
    a, out = render(300)
    w, h, ch, rows = png_pixels(a)
    assert (w, h) == (800, 450), (w, h)
    assert "measured 8 groups" in out and "core bytes" in out, out
    b, _ = render(300)
    assert hashlib.sha256(a).digest() == hashlib.sha256(b).digest(), "same frame twice differs"
    marks = {}
    for n in (1, 30, 60, 100, 200, 400, 600, 830, 950):
        d, _ = render(n); _, _, c2, r2 = png_pixels(d); marks[n] = (hashlib.sha256(d).hexdigest()[:12], dark(r2, c2))
    assert len({v[0] for v in marks.values()}) == len(marks), "frames repeat: %s" % marks
    assert marks[1][1] < marks[30][1] < marks[60][1], "ink does not reveal over the opening scene: %s" % marks
    assert all(v[1] > 0 for v in marks.values()), "a frame is blank"
    print("film check: %d frames, 800x450, deterministic, ink reveals %d -> %d -> %d dark pixels"
          % (len(marks) + 2, marks[1][1], marks[30][1], marks[60][1]))

main()
