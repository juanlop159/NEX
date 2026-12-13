"""Exact rational fit and integer 2x reconstruction oracle. No external data."""
from fractions import Fraction
import argparse
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from film_test_io import read, write

ROOT = Path(__file__).resolve().parents[1]
OFFSETS = [(1, 0), (0, 1), (1, 1), (-1, 1), (2, 0), (0, 2)]


def features(w, h, rgb, pixel, channel):
    y, x = divmod(pixel, w)

    def at(dx, dy):
        i = min(h-1, max(0, y+dy))*w + min(w-1, max(0, x+dx))
        return rgb[3*i:3*i+3]

    def light(dx, dy):
        r, g, b = at(dx, dy)
        return r+2*g+b

    u, v = light(1, 0)-light(-1, 0), light(0, 1)-light(0, -1)
    group = (1 if abs(u)+abs(v) < 32 else 2 if abs(u) > 2*abs(v)
             else 3 if abs(v) > 2*abs(u) else 4 if u*v >= 0 else 5)
    pairs = [(at(a, b)[channel], at(-a, -b)[channel]) for a, b in OFFSETS]
    return group, [a-b for a, b in pairs], [a+b-2*rgb[3*pixel+channel] for a, b in pairs]


def solve(rows, prior, strength):
    # Rational elimination by rows, followed by back substitution.
    m = [[Fraction(sum(x[i]*x[j] for x, _ in rows) + strength*(i == j))
          for j in range(6)] +
         [sum(x[i]*y for x, y in rows) + Fraction(strength*prior[i], 4096)]
         for i in range(6)]
    for i, row in enumerate(m):
        for j in range(i+1, 6):
            factor = m[j][i]/row[i]
            m[j] = [a-factor*b for a, b in zip(m[j], row)]
    out = [0]*6
    for i in reversed(range(6)):
        out[i] = (m[i][-1]-sum(x*y for x, y in zip(out, m[i])))/m[i][i]
    return [math.floor(4096*v+Fraction(1, 2)) for v in out]


def fit(rgb, w, h, count):
    blocks = []
    for y in range(h):
        for x in range(w):
            for c in range(3):
                blocks.append([rgb[3*((2*y+j)*2*w+2*x+i)+c] for j in range(2) for i in range(2)])
    low = bytes((sum(block)+2)//4 for block in blocks)
    rows = [[] for _ in range(6)]
    seed = 17
    for i in range(count):
        lo, hi = i*w*h//count, (i+1)*w*h//count
        seed = 16807*seed % 2147483647
        p, c = lo+seed % (hi-lo), i % 3
        group, odd, even = features(w, h, low, p, c)
        a, b, d, e = blocks[3*p+c]
        record = ((odd, b-a+e-d), (odd, d-a+e-b), (even, a-b-d+e))
        rows[0].append(record)
        rows[group].append(record)
    prior = [2048, 0, 0, 0, 0, 0, 0, 2048, 0, 0, 0, 0, 0, 0, 256, -256, 0, 0]
    result = []
    for group, samples in enumerate(rows):
        for i in range(3):
            result.extend(solve([r[i] for r in samples], prior[6*i:6*i+6], (8 if group else 4)*count))
        if not group:
            prior = result[:]
    return result


def render(rgb, w, h, model, adaptive):
    out = bytearray(12*w*h)
    for index, center in enumerate(rgb):
        pixel, c = divmod(index, 3)
        y, x = divmod(pixel, w)
        group, odd, even = features(w, h, rgb, pixel, c)
        base = 18*group if adaptive else 0
        dx, dy, cross = [sum(a*b for a, b in zip(row, model[base+6*i:base+6*i+6]))
                         for i, row in enumerate((odd, odd, even))]
        values = [sx*dx+sy*dy+sx*sy*cross for sy in (-1, 1) for sx in (-1, 1)]
        if center in (0, 255):
            values = [0]*4
        den = max(16384, math.ceil(-min(values)/max(1, center)),
                  math.ceil(max(values)/max(1, 255-center)))
        rounded = [center+x//den for x in values]
        order = sorted(range(4), key=lambda k: -(values[k] % den))
        for i in order[:4*center-sum(rounded)]:
            rounded[i] += 1
        assert sum(rounded) == 4*center
        for i, val in enumerate(rounded):
            out[3*((2*y+i//2)*2*w+2*x+i%2)+c] = val
    return bytes(out)


def check(exe, d):
    def invoke(route, program, *args, fail=False):
        p = subprocess.run([exe, route, ROOT/"tools"/("vision_detail"+program+".nex"), *map(str, args)],
                           cwd=d, capture_output=True, text=True, timeout=120)
        assert (p.returncode != 0) == fail, (program, args, p.stderr)
        return p.stdout

    model, image = d/"detail.json", d/"detail.png"
    invoke("run", "_train", -1, 512, 512, 65536)
    invoke("run", "", -1, 512, 512, 1)
    assert not list(d.iterdir())
    for args in ((0, 9, 8, 16), (0, 8, 8, 17), (0, 8, 8, 0), (1, 8, 8, 16)):
        invoke("run", "_train", *args, fail=True)
    for args in ((-1, 513, 1, 0), (-1, 2.5, 2, 0), (-1, 0, 1, 1), (-1, 1, 1, 2)):
        invoke("run", "", *args, fail=True)
    training = bytes((71*k+11*(k//13)**2+k//29) % 256 for k in range(3*32*28))
    write(d/"train.png", 32, 28, training)
    want = fit(training, 16, 14, 173)
    fixture = bytes((0, 255, 128, 1, 254, 55, 7, 39, 180)[i % 9] if i < 15
                    else (37*i+i//7*53) % 256 for i in range(3*13*11))
    routes = []
    for route in ("run", "interpret"):
        invoke(route, "_train", 0, 32, 28, 173)
        blob = model.read_bytes()
        assert json.loads(blob)["q12"] == want
        outputs = [blob]
        for w, h, data in ((13, 11, fixture), (1, 3, fixture[:9]), (2, 1, fixture[:6]),
                           (1, 1, fixture[:3]), (5, 3, bytes([0, 128, 255])*15)):
            write(d/"frame.png", w, h, data)
            for adaptive in (0, 1):
                invoke(route, "", 0, w, h, adaptive)
                assert read(image, 2*w, 2*h) == render(data, w, h, want, adaptive)
                outputs.append(image.read_bytes())
                image.rename(d/"target.png")
                invoke(route, "_pair", 2*w, 2*h)
                assert read(d/"frame.png", w, h) == data
        routes.append(outputs)
    assert routes[0] == routes[1] and routes[0][1] != routes[0][2]
    invoke("run", "", 0, 5, 4, 1, fail=True)
    for invalid in (blob+b"X", blob.replace(b"/1", b"/2"), b"{}",
                    blob.replace(str(want[0]).encode(), b"9999999", 1),
                    blob.replace(str(want[0]).encode(), b"true", 1)):
        model.write_bytes(invalid)
        invoke("run", "", 0, 5, 3, 1, fail=True)
        assert not image.exists()
    print("PASS 108 rational coefficients, 10 exact PNG pairs, exact RGB round trips, 14 refusals")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nex", type=Path)
    with TemporaryDirectory() as directory:
        check(parser.parse_args().nex.resolve(strict=True), Path(directory))
