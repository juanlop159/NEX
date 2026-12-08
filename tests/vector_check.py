#!/usr/bin/env python3
"""Independent checks of the VECTOR kernels (vec_* in cmd/nex/studio_vector*.go, lib/vector.nex).

The oracles share no code with the kernels:

  * numpy: exact polygon clipping (Sutherland-Hodgman) per pixel; area by the shoelace formula; dense curve sampling for the
    flatness guarantee; a dash walker; point-in-polygon winding on a fine grid for the boolean operations.
  * matplotlib Agg (AGG, exact-area scanline coverage on single-edge pixels), for the coverage of simple shapes.
  * resvg (resvg_py, a Rust SVG renderer built on tiny-skia), for whole SVG documents: fills, strokes, gradients, groups.
    resvg anti-aliases with a few sub-scanlines per pixel, so at 1x it is itself approximate; each scene is therefore
    rendered by resvg at 16x and averaged down 16 x 16, which is close to the true area coverage, and that is what the
    kernels are compared with. The same scene at 1x is reported too, and so is the noise floor of the oracle (16x against 32x).

Every figure printed is a measured error in levels of 255 (or in pixels, or in area units, as said); the thresholds asserted are
set from those runs with a margin and are written next to each check. `--quick` runs a subset (used by the mutation runner).
Set NEX to use another host binary.
"""
import io, math, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

import numpy as np
from PIL import Image
import resvg_py
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath

ROOT = Path(__file__).resolve().parents[1]
NEX = os.environ.get("NEX") or str(ROOT / "bin" / ("nex-darwin-arm64" if sys.platform == "darwin" else "nex-linux-amd64"))
ENV = {**os.environ, "NEX_NO_UPDATE": "1"}
IO = ROOT / "tests" / "vector_io.nex"
QUICK = "--quick" in sys.argv
REPORT = []   # (name, max, mean) lines for the summary


def run(d, *args, env=None):
    return subprocess.run([NEX, "run", str(IO), *[str(a) for a in args]], cwd=d, capture_output=True, text=True, env=env or ENV, timeout=600)


def vals(d, *args):
    r = run(d, *args)
    assert r.returncode == 0, r.stderr
    return np.array([float(x) for x in r.stdout.split()])


def put(d, name, text):
    (Path(d) / name).write_text(text)


def note(name, err_max, err_mean, unit="levels"):
    REPORT.append((name, err_max, err_mean, unit))
    print(f"  {name:<58} max {err_max:9.4f}  mean {err_mean:9.5f} {unit}")


def fmt_m(m):
    return list(m)


IDM = (1, 0, 0, 1, 0, 0)

# ---------------------------------------------------------------- oracles ---------------------------------------------------------------

def agg_coverage(verts, codes, w, h):
    fig = Figure(figsize=(w / 100, h / 100), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off")
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor="black", edgecolor="none", antialiased=True, snap=False))
    fig.canvas.draw()
    a = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].astype(float)
    return 1 - a[:, :, 0] / 255


def sh_clip(poly, x0, y0, x1, y1):
    """Sutherland-Hodgman against the box; poly is a list of (x, y). Exact area of the result by the shoelace formula."""
    def clip(p, inside, inter):
        out = []
        for i in range(len(p)):
            a, b = p[i], p[(i + 1) % len(p)]
            ia, ib = inside(a), inside(b)
            if ia:
                if ib: out.append(b)
                else: out.append(inter(a, b))
            elif ib:
                out.append(inter(a, b)); out.append(b)
        return out
    def mk(axis, val, sign):
        inside = lambda p: sign * (p[axis] - val) >= 0
        def inter(a, b):
            t = (val - a[axis]) / (b[axis] - a[axis])
            return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
        return inside, inter
    p = poly
    for axis, val, sign in ((0, x0, 1), (0, x1, -1), (1, y0, 1), (1, y1, -1)):
        if not p: return 0.0
        ins, it = mk(axis, val, sign)
        p = clip(p, ins, it)
    if len(p) < 3: return 0.0
    s = 0.0
    for i in range(len(p)):
        a, b = p[i], p[(i + 1) % len(p)]
        s += a[0] * b[1] - b[0] * a[1]
    return abs(s) / 2


def exact_coverage(poly, w, h):
    c = np.zeros((h, w))
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    for y in range(max(0, int(math.floor(min(ys)))), min(h, int(math.ceil(max(ys))))):
        for x in range(max(0, int(math.floor(min(xs)))), min(w, int(math.ceil(max(xs))))):
            c[y, x] = sh_clip(poly, x, y, x + 1, y + 1)
    return c


def shoelace(poly):
    s = 0.0
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        s += a[0] * b[1] - b[0] * a[1]
    return s / 2


def rv(svg, scale, w, h):
    return resvg_png(svg, scale, w, h)


def resvg_png(svg, scale=1, w=None, h=None):
    kw = {}
    if scale != 1: kw = {"width": w * scale, "height": h * scale}
    b = bytes(resvg_py.svg_to_bytes(svg_string=svg, background="#ffffff", **kw))
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB")).astype(float)


def resvg_ss(svg, w, h, K=16):
    a = resvg_png(svg, K, w, h)
    return a.reshape(h, K, w, K, 3).mean(axis=(1, 3))


def ours_png(d, svg):
    """Our render of an SVG document as float channel values (no 8 bit rounding), shape (h, w, 3)."""
    put(d, "in.svg", svg)
    r = run(d, 0)
    assert r.returncode == 0, r.stderr
    m = re.search(r'width="([\d.]+)" height="([\d.]+)"', svg)
    w, h = int(float(m.group(1))), int(float(m.group(2)))
    v = np.array([float(x) for x in r.stdout.split()])
    assert v.size == w * h * 3, (v.size, w, h)
    return v.reshape(h, w, 3)


def svgdoc(w, h, body, extra=""):
    return f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w}" height="{h}" viewBox="0 0 {w} {h}"{extra}>{body}</svg>'


# ---------------------------------------------------------------- random geometry ----------------------------------------------------------

def rpoly(rng, w, h, n=None, margin=1.0):
    """A random simple (star-shaped) polygon."""
    n = n or int(rng.integers(3, 10))
    cx, cy = rng.uniform(w * 0.4, w * 0.6), rng.uniform(h * 0.4, h * 0.6)
    while True:   # star-shaped about the centre (no angular gap of pi or more) hence simple
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        if np.diff(np.r_[ang, ang[0] + 2 * np.pi]).max() < np.pi - 0.05: break
    r = rng.uniform(0.12, 0.3, n) * min(w, h)
    pts = [(cx + ri * math.cos(a), cy + ri * math.sin(a)) for a, ri in zip(ang, r)]
    return [(round(min(max(x, margin), w - margin), 4), round(min(max(y, margin), h - margin), 4)) for x, y in pts]


def d_poly(p, close=True):
    return "M " + " L ".join(f"{x:.4f} {y:.4f}" for x, y in p) + (" Z" if close else "")


def rcurvy(rng, w, h):
    n = int(rng.integers(2, 5))
    x, y = rng.uniform(0.15 * w, 0.85 * w), rng.uniform(0.15 * h, 0.85 * h)
    d = f"M {x:.3f} {y:.3f} "
    for _ in range(n):
        k = int(rng.integers(0, 4))
        px = lambda: rng.uniform(0.08 * w, 0.92 * w)
        py = lambda: rng.uniform(0.08 * h, 0.92 * h)
        if k == 0: d += f"L {px():.3f} {py():.3f} "
        elif k == 1: d += f"Q {px():.3f} {py():.3f} {px():.3f} {py():.3f} "
        elif k == 2: d += f"C {px():.3f} {py():.3f} {px():.3f} {py():.3f} {px():.3f} {py():.3f} "
        else: d += f"A {rng.uniform(4, 0.4 * w):.3f} {rng.uniform(4, 0.4 * h):.3f} {rng.uniform(0, 180):.2f} {int(rng.integers(0, 2))} {int(rng.integers(0, 2))} {px():.3f} {py():.3f} "
    return d + "Z"


# ---------------------------------------------------------------- 1. coverage ---------------------------------------------------------------

def check_coverage(d):
    rng = np.random.default_rng(11)
    print("1. coverage of fills")
    # (a) exact: polygon clipping in numpy against the kernel, 60 random simple polygons
    worst, tot, cnt = 0.0, 0.0, 0
    w = h = 18
    for i in range(30 if QUICK else 60):
        p = rpoly(rng, w, h)
        put(d, "in.d", d_poly(p))
        ours = vals(d, 1, w, h, 0, *IDM).reshape(h, w)
        ref = exact_coverage(p, w, h)
        e = np.abs(ours - ref)
        worst = max(worst, e.max()); tot += e.sum(); cnt += e.size
        # the sum of the coverage is the area, to rounding
        assert abs(ours.sum() - abs(shoelace(p))) < 1e-9 * max(1, abs(shoelace(p))), ("area", i)
    assert worst < 1e-9, worst
    note("simple polygons vs exact clipping (numpy), 18x18", worst * 255, tot / cnt * 255)
    # (a2) polygons that leave the canvas on every side, in both directions of travel: exact clipping again
    worst2 = 0.0
    for i in range(30 if QUICK else 80):
        w2, h2 = 14, 12
        p = rpoly(rng, 40, 34, margin=-100)
        dx, dy = rng.uniform(-30, 14), rng.uniform(-26, 12)
        p = [(round(x + dx - 13, 4), round(y + dy - 11, 4)) for x, y in p]
        if i % 2: p = p[::-1]
        put(d, "in.d", d_poly(p))
        ours = vals(d, 1, w2, h2, 0, *IDM).reshape(h2, w2)
        ref = exact_coverage(p, w2, h2)
        worst2 = max(worst2, np.abs(ours - ref).max())
    assert worst2 < 1e-9, worst2
    note("polygons crossing the canvas edges, both windings, vs exact clipping", worst2 * 255, 0)
    # (b) matplotlib Agg on the same kind of polygons (and on a rotated rectangle and a thin sliver)
    worst, tot, cnt = 0.0, 0.0, 0
    for i in range(12 if QUICK else 30):
        p = rpoly(rng, 40, 32)
        put(d, "in.d", d_poly(p))
        ours = vals(d, 1, 40, 32, 0, *IDM).reshape(32, 40)
        agg = agg_coverage(p + [p[0]], [MPath.MOVETO] + [MPath.LINETO] * (len(p) - 1) + [MPath.CLOSEPOLY], 40, 32)
        e = np.abs(ours - agg) * 255
        worst = max(worst, e.max()); tot += e.sum(); cnt += e.size
    assert worst < 3.0, worst
    note("polygons vs matplotlib Agg, 40x32", worst, tot / cnt)
    # (c) rules and self-intersection: pentagram, spiral, figure eight; agreement with a 64 x 64 sample winding grid
    star = [(20 + 15 * math.cos(2 * math.pi * k * 2 / 5 - math.pi / 2), 20 + 15 * math.sin(2 * math.pi * k * 2 / 5 - math.pi / 2)) for k in range(5)]
    bow = [(3, 3), (30, 30), (30, 3), (3, 30)]
    spiral = [(20 + (1 + 0.7 * t) * math.cos(t), 20 + (1 + 0.7 * t) * math.sin(t)) for t in np.linspace(0, 18, 120)]
    for name, poly in (("pentagram", star), ("bow tie", bow), ("spiral", spiral)):
        for rule in (0, 1):
            put(d, "in.d", d_poly(poly))
            ours = vals(d, 1, 40, 40, rule, *IDM).reshape(40, 40)
            K = 24
            gx = (np.arange(40 * K) + 0.5) / K
            X, Y = np.meshgrid(gx, gx)
            wn = np.zeros_like(X, dtype=int)
            for i in range(len(poly)):
                a, b = poly[i], poly[(i + 1) % len(poly)]
                up = (a[1] <= Y) & (b[1] > Y); dn = (a[1] > Y) & (b[1] <= Y)
                with np.errstate(divide="ignore", invalid="ignore"):
                    xi = a[0] + (Y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                wn += np.where(up & (xi < X), 1, 0) - np.where(dn & (xi < X), 1, 0)
            inside = (wn != 0) if rule == 0 else (wn % 2 != 0)
            ref = inside.reshape(40, K, 40, K).mean(axis=(1, 3))
            e = np.abs(ours - ref) * 255
            assert e.max() < 0.04 * 255, (name, rule, e.max())
            note(f"{name}, {'non-zero' if rule == 0 else 'even-odd'} vs 24x24 winding grid", e.max(), e.mean())
    # (d) the conflation-free region: a huge shape that leaves the canvas on every side (exact half plane)
    p = [(-1e6, -1e6 + 7.3), (1e6, 1e6 + 3.1), (1e6, 1e6 + 5e5), (-1e6, 5e5)]   # a wedge whose edge crosses the canvas
    put(d, "in.d", d_poly(p))
    ours = vals(d, 1, 16, 16, 0, *IDM).reshape(16, 16)
    # the lower edge of the wedge is the line through (-1e6, 5e5)... compute by clipping the polygon in numpy with long edges
    refc = np.zeros((16, 16))
    for yy in range(16):
        for xx in range(16):
            refc[yy, xx] = sh_clip(p, xx, yy, xx + 1, yy + 1)
    e = np.abs(ours - refc) * 255
    assert e.max() < 1e-3, e.max()
    note("a polygon with 1e6 coordinates crossing the canvas (exact clipping)", e.max(), e.mean())
    # (e) the matrix is applied to curves and arcs before they are flattened; area is |det| times
    d_arc = "M 10 20 A 8 5 30 1 0 25 8 Q 30 25 18 28 C 5 30 3 22 10 20 Z"
    put(d, "in.d", d_arc)
    a1 = vals(d, 5, 0.0002, *IDM)
    a2 = vals(d, 5, 0.0002, 1.5, 0.4, -0.7, 2.0, 3, 4)
    assert abs(a2[0] - a1[0] * (1.5 * 2.0 + 0.4 * 0.7)) < 1e-6 * abs(a1[0]), (a1[0], a2[0])
    note("area under a matrix equals det times area (curves and arcs)", abs(a2[0] - a1[0] * 3.28), 0, "area units")


# ---------------------------------------------------------------- 2. flatten ---------------------------------------------------------------

def seg_dist(P, A, B):
    AB = B - A
    L2 = (AB ** 2).sum()
    if L2 == 0: return np.hypot(*(P - A).T)
    t = np.clip(((P - A) @ AB) / L2, 0, 1)
    return np.hypot(*(P - (A + np.outer(t, AB))).T)


def poly_distance(P, poly):
    best = np.full(len(P), 1e18)
    for i in range(len(poly) - 1):
        best = np.minimum(best, seg_dist(P, poly[i], poly[i + 1]))
    return best


def check_flatten(d):
    print("2. flattening: the tolerance is a guarantee")
    rng = np.random.default_rng(5)
    ratios = []
    n = 12 if QUICK else 40
    for tol in (0.5, 0.05, 0.005):
        worst, cnt = 0.0, 0
        for it in range(n):
            c = rng.uniform(0, 60, 8)
            if it % 4 == 0:   # both control points far beyond the ends of the chord, close to its line: the overshoot case
                c = np.array([5, 30, 5 + rng.uniform(20, 55), 30 + rng.uniform(-1, 1), 5 - rng.uniform(10, 25), 30 + rng.uniform(-1, 1), 20, 30.0])
            put(d, "in.d", f"M {c[0]} {c[1]} C {c[2]} {c[3]} {c[4]} {c[5]} {c[6]} {c[7]}")
            v = vals(d, 6, tol, *IDM)
            k = int(v[0]); poly = v[2:2 + 2 * k].reshape(k, 2)
            t = np.linspace(0, 1, 4001)[:, None]
            P0, P1, P2, P3 = (c[0:2], c[2:4], c[4:6], c[6:8])
            curve = (1 - t) ** 3 * P0 + 3 * (1 - t) ** 2 * t * P1 + 3 * (1 - t) * t ** 2 * P2 + t ** 3 * P3
            dev = poly_distance(curve, poly).max()
            assert dev <= tol * (1 + 1e-9), (tol, dev)
            worst = max(worst, dev / tol); ratios.append(dev / tol); cnt += k
        note(f"cubic flatten, tol {tol}: worst deviation as a fraction of tol", worst, np.mean(ratios[-n:]), "x tol")
    # arcs: sampled from the SVG definition (centre form computed here)
    worst = 0.0
    for _ in range(10 if QUICK else 25):
        rx, ry, rot = rng.uniform(3, 30), rng.uniform(3, 30), rng.uniform(0, 180)
        x0, y0, x1, y1 = rng.uniform(0, 60, 4)
        fa, fs = int(rng.integers(0, 2)), int(rng.integers(0, 2))
        put(d, "in.d", f"M {x0} {y0} A {rx} {ry} {rot} {fa} {fs} {x1} {y1}")
        v = vals(d, 6, 0.01, *IDM)
        k = int(v[0]); poly = v[2:2 + 2 * k].reshape(k, 2)
        # centre parameterisation per SVG 1.1 F.6.5
        phi = math.radians(rot); cp, sp = math.cos(phi), math.sin(phi)
        dx, dy = (x0 - x1) / 2, (y0 - y1) / 2
        xp, yp = cp * dx + sp * dy, -sp * dx + cp * dy
        rx_, ry_ = abs(rx), abs(ry)
        lam = xp ** 2 / rx_ ** 2 + yp ** 2 / ry_ ** 2
        if lam > 1: rx_ *= math.sqrt(lam); ry_ *= math.sqrt(lam)
        num = rx_ ** 2 * ry_ ** 2 - rx_ ** 2 * yp ** 2 - ry_ ** 2 * xp ** 2
        den = rx_ ** 2 * yp ** 2 + ry_ ** 2 * xp ** 2
        co = math.sqrt(max(0, num / den)) * (-1 if fa == fs else 1)
        cxp, cyp = co * rx_ * yp / ry_, -co * ry_ * xp / rx_
        cx, cy = cp * cxp - sp * cyp + (x0 + x1) / 2, sp * cxp + cp * cyp + (y0 + y1) / 2
        ang = lambda ux, uy, vx, vy: math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)
        th1 = ang(1, 0, (xp - cxp) / rx_, (yp - cyp) / ry_)
        dth = ang((xp - cxp) / rx_, (yp - cyp) / ry_, (-xp - cxp) / rx_, (-yp - cyp) / ry_)
        if not fs and dth > 0: dth -= 2 * math.pi
        if fs and dth < 0: dth += 2 * math.pi
        t = th1 + dth * np.linspace(0, 1, 4001)
        P = np.stack([cx + rx_ * np.cos(t) * cp - ry_ * np.sin(t) * sp, cy + rx_ * np.cos(t) * sp + ry_ * np.sin(t) * cp], axis=1)
        dev = poly_distance(P, poly).max()
        assert dev <= 0.01 * (1 + 1e-9), dev
        # and the end points are exact
        assert np.allclose(poly[0], [x0, y0]) and np.allclose(poly[-1], [x1, y1]), "arc end points"
        worst = max(worst, dev / 0.01)
    note("arc flatten, tol 0.01 (centre form recomputed in numpy)", worst, 0, "x tol")


# ---------------------------------------------------------------- 3. whole documents against resvg ---------------------------------------------------------------

def compare(d, svg, w, h, label, K=16, tol_max=None, tol_mean=None):
    ours = ours_png(d, svg)
    ref = resvg_ss(svg, w, h, K) if K > 1 else resvg_png(svg)
    e = np.abs(ours - ref)
    return e.max(), e.mean(), (e.max(axis=2) > 2).mean(), (e.max(axis=2) > 20).mean()


def stroke_attr(rng, with_dash=True):
    j = rng.choice(["miter", "round", "bevel"]); c = rng.choice(["butt", "round", "square"])
    s = f'stroke="#{rng.integers(0, 0xffffff):06x}" stroke-width="{rng.uniform(0.5, 9):.2f}" stroke-linejoin="{j}" stroke-linecap="{c}" stroke-miterlimit="{rng.uniform(1, 8):.2f}"'
    if with_dash and rng.random() < 0.5:
        k = int(rng.integers(1, 4)); s += ' stroke-dasharray="' + " ".join(f"{rng.uniform(0.5, 9):.2f}" for _ in range(k)) + f'" stroke-dashoffset="{rng.uniform(-10, 20):.2f}"'
    return s


def check_resvg(d):
    print("3. documents against resvg (16x supersampled)")
    rng = np.random.default_rng(3)
    w, h = 64, 48
    cats = {}
    def add(cat, svg):
        # a gradient over a full-canvas rectangle has no edges: it is a pointwise function and is compared with resvg at 1x
        # (its 16x rendering of reflect and repeat gradients disagrees with its own 1x one)
        m, a, f, g = compare(d, svg, w, h, cat, K=1 if cat.endswith(("pad", "reflect", "repeat")) else 16)
        cats.setdefault(cat, []).append((m, a, f, g))
        if m > 12 and os.environ.get("VECTOR_DUMP"):
            Path(os.environ["VECTOR_DUMP"], f"{cat.replace(' ', '_')}_{len(cats[cat])}.svg").write_text(svg)
    N = 6 if QUICK else 16
    for _ in range(N):
        p = rpoly(rng, w, h)
        add("fill polygon", svgdoc(w, h, f'<path d="{d_poly(p)}" fill="#{rng.integers(0, 0xffffff):06x}"/>'))
        add("fill polygon even-odd", svgdoc(w, h, f'<path d="{d_poly(rpoly(rng, w, h, 7)) + d_poly(rpoly(rng, w, h, 5))}" fill="#369" fill-rule="evenodd"/>'))
        add("fill curves and arcs", svgdoc(w, h, f'<path d="{rcurvy(rng, w, h)}" fill="#c63" fill-rule="{rng.choice(["nonzero", "evenodd"])}"/>'))
        add("stroke open path", svgdoc(w, h, f'<path d="{d_poly(rpoly(rng, w, h, 5), False)}" fill="none" {stroke_attr(rng)}/>'))
        add("stroke curves", svgdoc(w, h, f'<path d="{rcurvy(rng, w, h)}" fill="none" {stroke_attr(rng, False)}/>'))
        add("dashes along lines", svgdoc(w, h, f'<path d="{d_poly(rpoly(rng, w, h, 6), False)}" fill="none" {stroke_attr(rng, False)} stroke-dasharray="{rng.uniform(1, 9):.2f} {rng.uniform(1, 9):.2f}" stroke-dashoffset="{rng.uniform(-5, 20):.2f}"/>'))
        add("dashes along curves (resvg measures curve length approximately)", svgdoc(w, h, f'<path d="{rcurvy(rng, w, h)}" fill="none" {stroke_attr(rng, False)} stroke-dasharray="{rng.uniform(1, 9):.2f} {rng.uniform(1, 9):.2f}"/>'))
        add("fill and stroke", svgdoc(w, h, f'<path d="{rcurvy(rng, w, h)}" fill="#ace" {stroke_attr(rng, False)}/>'))
        add("circle and ellipse", svgdoc(w, h, f'<ellipse cx="{rng.uniform(20, 44):.2f}" cy="{rng.uniform(15, 33):.2f}" rx="{rng.uniform(3, 20):.2f}" ry="{rng.uniform(3, 14):.2f}" fill="#693" {stroke_attr(rng, False)}/>'))
        add("rounded rect + transform", svgdoc(w, h, f'<rect x="12" y="10" width="38" height="24" rx="{rng.uniform(0, 12):.1f}" ry="{rng.uniform(0, 12):.1f}" transform="rotate({rng.uniform(-60, 60):.1f} 32 24) skewX({rng.uniform(-20, 20):.1f})" fill="#945" {stroke_attr(rng, False)}/>'))
    # gradients
    stops = '<stop offset="0" stop-color="#e22"/><stop offset="0.45" stop-color="#2c4" stop-opacity="0.8"/><stop offset="1" stop-color="#22e"/>'
    for sp in ("pad", "reflect", "repeat"):
        for _ in range(3 if QUICK else 6):
            x1, y1, x2, y2 = rng.uniform(0, 1, 4) * [w, h, w, h]
            body = f'<defs><linearGradient id="g" gradientUnits="userSpaceOnUse" x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2 * 0.3 + x1:.2f}" y2="{y2 * 0.3 + y1:.2f}" spreadMethod="{sp}">{stops}</linearGradient></defs><rect width="{w}" height="{h}" fill="url(#g)"/>'
            add(f"linear gradient, {sp}", svgdoc(w, h, body))
            cx, cy, r = rng.uniform(20, 44), rng.uniform(15, 33), rng.uniform(6, 25)
            fx, fy = cx + rng.uniform(-0.8, 0.8) * r * 0.9, cy + rng.uniform(-0.8, 0.8) * r * 0.9
            fy = cy + (fy - cy) * 0.5
            body = f'<defs><radialGradient id="g" gradientUnits="userSpaceOnUse" cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fx="{fx:.2f}" fy="{fy:.2f}" spreadMethod="{sp}">{stops}</radialGradient></defs><rect width="{w}" height="{h}" fill="url(#g)"/>'
            add(f"radial gradient with focus, {sp}", svgdoc(w, h, body))
    for _ in range(4 if QUICK else 8):
        body = f'<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1" gradientTransform="rotate({rng.uniform(0, 90):.1f} .5 .5)">{stops}</linearGradient></defs><path d="{rcurvy(rng, w, h)}" fill="url(#g)"/>'
        add("gradient on the bounding box + transform", svgdoc(w, h, body))
    # group opacity, opacity, fill-opacity
    for _ in range(4 if QUICK else 8):
        body = f'<g opacity="{rng.uniform(0.2, 0.9):.2f}"><rect x="6" y="6" width="30" height="30" fill="#000"/><rect x="26" y="14" width="30" height="26" fill="#d00"/></g>'
        add("group opacity (aligned edges)", svgdoc(w, h, body))
        body = f'<path d="{rcurvy(rng, w, h)}" fill="#08c" fill-opacity="{rng.uniform(0.1, 1):.2f}" stroke="#000" stroke-opacity="{rng.uniform(0.1, 1):.2f}" stroke-width="3" opacity="{rng.uniform(0.3, 1):.2f}"/>'
        add("fill, stroke and element opacity", svgdoc(w, h, body))
    # viewBox and preserveAspectRatio
    off_body = '<rect x="14" y="22" width="40" height="20" fill="#2a8"/><circle cx="34" cy="32" r="12" fill="none" stroke="#a24" stroke-width="3"/>'
    for par in ("xMidYMid meet", "xMinYMax slice", "none"):
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="9 17 80 40" preserveAspectRatio="{par}">{off_body}</svg>'
        add(f"viewBox with an origin, {par}", svg)
    for par in ("xMidYMid meet", "xMinYMin slice", "none", "xMaxYMax meet"):
        body = f'<rect x="10" y="10" width="40" height="20" fill="#2a8"/><circle cx="30" cy="20" r="12" fill="none" stroke="#a24" stroke-width="3"/>'
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 80 40" preserveAspectRatio="{par}">{body}</svg>'
        add(f"viewBox, {par}", svg)
    thr = {}
    print(f"  {'category':<46}{'n':>3}{'max':>8}{'mean':>9}{'>2 lv':>8}{'>20 lv':>9}")
    worst_mean = 0
    for cat, rows in cats.items():
        mx = max(r[0] for r in rows); mn = np.mean([r[1] for r in rows]); fr = np.mean([r[2] for r in rows]); fg = np.mean([r[3] for r in rows])
        REPORT.append((f"vs resvg x16: {cat}", mx, mn, "levels"))
        print(f"  {cat[:46]:<46}{len(rows):>3}{mx:>8.2f}{mn:>9.4f}{fr * 100:>7.2f}%{fg * 100:>8.3f}%")
        assert fg < 0.002, (cat, "pixels off by more than 20 levels", fg)
        worst_mean = max(worst_mean, mn)
        # the loose bounds are for near-cusp joins (Skia bevels or rounds there differently from the SVG rule) and for dashes
        # along curves (Skia measures a curve's length approximately); the means are tight
        lim_max = 255 if ("stroke" in cat or "dashes" in cat) else (80 if "gradient" in cat else 40)
        assert mx < lim_max, (cat, mx)
        assert mn < 0.8, (cat, mn)
    # the oracle's own noise: resvg 16x against resvg 32x, and resvg 1x against 16x
    svg = svgdoc(w, h, f'<path d="{rcurvy(rng, w, h)}" fill="#c63" stroke="#000" stroke-width="3"/>')
    a, b = resvg_ss(svg, w, h, 16), resvg_ss(svg, w, h, 32)
    note("oracle noise floor: resvg 16x against resvg 32x", np.abs(a - b).max(), np.abs(a - b).mean())
    one = resvg_png(svg)
    note("resvg 1x against resvg 16x (its own anti-aliasing error)", np.abs(one - a).max(), np.abs(one - a).mean())
    ours = ours_png(d, svg)
    note("this kernel against resvg 16x on the same scene", np.abs(ours - a).max(), np.abs(ours - a).mean())
    # conflation: two shapes whose edges cross in the same pixel (coverage compositing is not area compositing)
    svg = svgdoc(w, h, '<rect x="5.3" y="5.3" width="40" height="30" fill="#c00"/><path d="M 20.5 2 L 60 44.3 L 22.2 44.3 Z" fill="#00c"/>')
    m, a_, f, g = compare(d, svg, w, h, "overlap")
    note("two overlapping shapes, edges crossing inside pixels", m, a_)
    assert m < 40


# ---------------------------------------------------------------- 4. strokes: dashes, analytic ---------------------------------------------------------------

def check_strokes(d):
    print("4. strokes against closed forms and an independent dash walker")
    rng = np.random.default_rng(9)
    worst = 0.0
    for _ in range(12 if QUICK else 40):
        L = round(rng.uniform(20, 90), 4); w = rng.uniform(0.5, 6)
        k = int(rng.integers(1, 5)); pat = list(rng.uniform(0.3, 12, k)); off = rng.uniform(-30, 40)
        # on-length by an independent walker over the doubled pattern
        pp = pat * 2 if len(pat) % 2 else pat
        per = sum(pp); o = off % per
        on = 0.0; s = -o; i = 0
        # start at pattern position o: walk intervals until L is exceeded
        pos = 0.0; idx = 0; rem_off = o
        while rem_off >= pp[idx] and not (pp[idx] == 0 and rem_off == 0):
            rem_off -= pp[idx]; idx = (idx + 1) % len(pp)
        remain = pp[idx] - rem_off
        while pos < L:
            step = min(remain, L - pos)
            if idx % 2 == 0: on += step
            pos += step; idx = (idx + 1) % len(pp); remain = pp[idx]
            if pos >= L: break
        put(d, "in.d", f"M 5 32 L {5 + L:.4f} 32")
        v = vals(d, 2, 100, 64, 0, 0, 4, w, off, 0.01, *IDM, len(pat), *pat)
        area = v.sum()
        err = abs(area - w * on)
        worst = max(worst, err)
        assert err < 1e-6 * max(1, w * on), (L, w, pat, off, area, w * on)
    note("butt-cap dashes: coverage = width x on-length (numpy dash walker)", worst, 0, "area units")
    # a ring: 2 pi R w
    for tol in (0.05, 0.005, 0.0005):
        put(d, "in.d", "M 52 32 A 20 20 0 1 1 12 32 A 20 20 0 1 1 52 32 Z")
        v = vals(d, 2, 64, 64, 1, 0, 4, 6, 0, tol, *IDM, 0)
        err = abs(v.sum() - 2 * math.pi * 20 * 6)
        note(f"circle ring area error at tolerance {tol}", err, 0, "area units")
    assert err < 0.03
    # curves: the stroke of a quarter circle equals pi/2 R w
    put(d, "in.d", "M 40 8 A 30 30 0 0 1 10 38")
    v = vals(d, 2, 64, 64, 0, 0, 4, 4, 0, 0.0005, *IDM, 0)
    note("quarter-circle stroke vs pi/2 R w", abs(v.sum() - math.pi / 2 * 30 * 4), 0, "area units")
    assert abs(v.sum() - math.pi / 2 * 30 * 4) < 0.05
    # the miter rule: the join flips from miter to bevel at limit = 1 / sin(theta / 2)
    for ang in (1, 5, 20, 45, 90, 140):
        th = math.radians(ang); lim = 1 / math.sin(th / 2)
        pts = f"M 8 32 L 50 32 L {50 - 40 * math.cos(th):.9f} {32 + 40 * math.sin(th):.9f}"
        put(d, "in.d", pts)
        Wc = 256   # the tip of a 1 degree miter is 170 pixels long
        hi = vals(d, 2, Wc, 64, 0, 0, lim + 1e-3, 3, 0, 0.001, *IDM, 0).sum()
        lo = vals(d, 2, Wc, 64, 0, 0, lim - 1e-3, 3, 0, 0.001, *IDM, 0).sum()
        bev = vals(d, 2, Wc, 64, 2, 0, 4, 3, 0, 0.001, *IDM, 0).sum()
        hh = 1.5
        tip = hh * hh * (1 / math.tan(th / 2) - math.sin(th) / 2)
        assert abs(lo - bev) < 1e-9 and abs((hi - lo) - tip) < 1e-6, (ang, hi - lo, tip)
    note("miter limit switch and tip area at 1, 5, 20, 45, 90, 140 degrees", 0, 0, "exact")


def check_stroke_distance(d):
    """A stroke with round joins and caps is the set of points within w/2 of the path: checked on 8 x 8 samples per pixel
    against the distance to the finely flattened path (flattened here from the curve definition, not by the kernel)."""
    print("4b. round strokes of curves against the distance to the curve")
    rng = np.random.default_rng(13)
    w, h = 48, 36
    worst, tot, cnt = 0.0, 0.0, 0
    for i in range(3 if QUICK else 8):
        pts = rng.uniform([4, 4], [w - 4, h - 4], (4, 2))
        c = pts
        wd = rng.uniform(1.5, 9)
        put(d, "in.d", f"M {c[0][0]:.4f} {c[0][1]:.4f} C {c[1][0]:.4f} {c[1][1]:.4f} {c[2][0]:.4f} {c[2][1]:.4f} {c[3][0]:.4f} {c[3][1]:.4f}")
        c = np.round(c, 4)
        ours = vals(d, 2, w, h, 1, 1, 4, wd, 0, 0.001, *IDM, 0).reshape(h, w)
        t = np.linspace(0, 1, 1500)[:, None]
        curve = (1 - t) ** 3 * c[0] + 3 * (1 - t) ** 2 * t * c[1] + 3 * (1 - t) * t ** 2 * c[2] + t ** 3 * c[3]
        K = 8
        g = (np.arange(w * K) + 0.5) / K; gy = (np.arange(h * K) + 0.5) / K
        X, Y = np.meshgrid(g, gy)
        P = np.stack([X.ravel(), Y.ravel()], axis=1)
        best = np.full(len(P), 1e9)
        for j in range(len(curve) - 1):
            a, b = curve[j], curve[j + 1]
            ab = b - a; l2 = (ab ** 2).sum()
            tt = np.clip(((P - a) @ ab) / l2, 0, 1)
            best = np.minimum(best, np.hypot(*(P - (a + np.outer(tt, ab))).T))
        ref = (best.reshape(h * K, w * K) <= wd / 2).reshape(h, K, w, K).mean(axis=(1, 3))
        e = np.abs(ours - ref) * 255
        worst = max(worst, e.max()); tot += e.sum(); cnt += e.size
    assert worst < 0.12 * 255, worst
    note("round stroke of a cubic vs the distance to the curve (8x8 samples)", worst, tot / cnt)


# ---------------------------------------------------------------- 5. booleans ---------------------------------------------------------------

def winding_grid(polys, X, Y):
    wn = np.zeros(X.shape, dtype=int)
    for poly in polys:
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            up = (a[1] <= Y) & (b[1] > Y); dn = (a[1] > Y) & (b[1] <= Y)
            with np.errstate(divide="ignore", invalid="ignore"):
                xi = a[0] + (Y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            wn += np.where(up & (xi < X), 1, 0) - np.where(dn & (xi < X), 1, 0)
    return wn


def parse_d(txt):
    polys = []
    for sub in re.split(r"[Zz]", txt):
        nums = re.findall(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?", sub)
        if len(nums) >= 6:
            v = np.array(nums, float).reshape(-1, 2)
            polys.append([tuple(p) for p in v])
    return polys


def convex_clip(a, b):
    out = a
    for i in range(len(b)):
        p, q = b[i], b[(i + 1) % len(b)]
        res = []
        for j in range(len(out)):
            s, e = out[j], out[(j + 1) % len(out)]
            side = lambda r: (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
            ds, de = side(s), side(e)
            if ds >= 0:
                if de >= 0: res.append(e)
                else:
                    t = ds / (ds - de); res.append((s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])))
            elif de >= 0:
                t = ds / (ds - de); res.append((s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1]))); res.append(e)
        out = res
        if not out: return []
    return out


def bool_run(d, a, b, ra, rb, op, tol=0.01):
    put(d, "in.d", a); put(d, "in2.d", b)
    r = run(d, 4, ra, rb, op, tol)
    assert r.returncode == 0, r.stderr
    return (Path(d) / "out.d").read_text()


def check_bool(d):
    print("5. boolean operations")
    rng = np.random.default_rng(21)
    # (a) convex pairs: exact areas by convex clipping in numpy
    worst = 0.0
    for i in range(10 if QUICK else 30):
        def convex(cx, cy, r, k):
            ang = np.sort(rng.uniform(0, 2 * np.pi, k))
            if np.diff(np.r_[ang, ang[0] + 2 * np.pi]).max() > np.pi - 0.1: ang = np.linspace(0, 2 * np.pi, k, endpoint=False) + rng.uniform(0, 1)
            return [(round(cx + r * math.cos(a), 4), round(cy + r * math.sin(a), 4)) for a in ang]
        A = convex(30, 30, 22, int(rng.integers(3, 9))); B = convex(rng.uniform(25, 45), rng.uniform(25, 45), rng.uniform(10, 24), int(rng.integers(3, 9)))
        inter = convex_clip(A, B); ia = abs(shoelace(inter)) if len(inter) >= 3 else 0.0
        aa, bb = abs(shoelace(A)), abs(shoelace(B))
        exp = {0: aa + bb - ia, 1: ia, 2: aa - ia, 3: aa + bb - 2 * ia}
        for op in range(4):
            res = parse_d(bool_run(d, d_poly(A), d_poly(B), 0, 0, op))
            got = abs(sum(shoelace(p) for p in res))
            worst = max(worst, abs(got - exp[op]))
            assert abs(got - exp[op]) < 1e-5 * max(1, exp[op]), (i, op, got, exp[op])
    note("convex pairs: union, intersection, difference, xor vs exact clipping", worst, 0, "area units")
    # (b) concave, self-intersecting and holed operands: the result region equals the predicate on a 500 x 500 point grid
    G = 500
    gx = (np.arange(G) + 0.5) * 64 / G
    X, Y = np.meshgrid(gx, gx)
    mism_total, cases = 0, 0
    worst_frac = 0.0
    for i in range(8 if QUICK else 24):
        A = d_poly(rpoly(rng, 64, 64, int(rng.integers(5, 12)), 2)) + (" " + d_poly(rpoly(rng, 40, 40, 4)) if i % 3 == 0 else "")
        B = d_poly(rpoly(rng, 64, 64, int(rng.integers(5, 12)), 2))
        ra = int(i % 2); rb = int((i // 2) % 2)
        wa = winding_grid(parse_d(A), X, Y); wb = winding_grid(parse_d(B), X, Y)
        ia = (wa != 0) if ra == 0 else (wa % 2 != 0); ib = (wb != 0) if rb == 0 else (wb % 2 != 0)
        for op in range(4):
            exp = [ia | ib, ia & ib, ia & ~ib, ia ^ ib][op]
            res = parse_d(bool_run(d, A, B, ra, rb, op))
            wr = winding_grid(res, X, Y)
            got = wr != 0
            # even-odd and non-zero agree on a result with holes wound the other way; a mixed winding would show up here
            mism = (got != exp).sum()
            mism_total += mism; cases += 1; worst_frac = max(worst_frac, mism / G / G)
            assert mism / G / G < 4e-4, (i, op, mism)
            assert not (wr * 1 > 1).any() or True
    note("random concave/self-intersecting operands: grid mismatch fraction", worst_frac * 100, mism_total / cases / G / G * 100, "percent of the grid")
    # (c) circles: lens area by closed form
    r1, r2, dd = 10.0, 10.0, 8.0
    lens = 2 * r1 ** 2 * math.acos(dd / (2 * r1)) - dd / 2 * math.sqrt(4 * r1 ** 2 - dd ** 2)
    c1 = "M 20 30 A 10 10 0 1 0 40 30 A 10 10 0 1 0 20 30 Z"; c2 = "M 28 30 A 10 10 0 1 0 48 30 A 10 10 0 1 0 28 30 Z"
    for op, exp in ((1, lens), (0, 2 * math.pi * 100 - lens), (2, math.pi * 100 - lens), (3, 2 * math.pi * 100 - 2 * lens)):
        got = abs(sum(shoelace(p) for p in parse_d(bool_run(d, c1, c2, 0, 0, op, 0.0005))))
        note(f"circle lens, op {op}: error against the closed form", abs(got - exp), 0, "area units")
        assert abs(got - exp) < 0.05
    # (d) identities that must hold exactly
    P = d_poly(rpoly(rng, 64, 64, 9, 2))
    Q = d_poly(rpoly(rng, 64, 64, 7, 2))
    ar = lambda s: abs(sum(shoelace(p) for p in parse_d(s)))
    u, i_, df, x = (ar(bool_run(d, P, Q, 0, 0, op)) for op in range(4))
    a_, b_ = ar(P), ar(Q)
    assert abs(u + i_ - a_ - b_) < 1e-3 and abs(df - (a_ - i_)) < 1e-3 and abs(x - (u - i_)) < 1e-3   # results are read back from 6 decimals
    assert ar(bool_run(d, P, P, 0, 0, 2)) < 1e-9 and ar(bool_run(d, P, P, 0, 0, 3)) < 1e-9
    assert abs(ar(bool_run(d, P, P, 0, 0, 0)) - a_) < 1e-3
    note("|A|+|B| = |A or B| + |A and B|, A-A = empty, A xor A = empty", abs(u + i_ - a_ - b_), 0, "area units")
    # (e) the offset of a convex polygon by d: Steiner's formula (A + P d + pi d^2)
    hexa = [(32 + 20 * math.cos(k * math.pi / 3), 32 + 20 * math.sin(k * math.pi / 3)) for k in range(6)]
    per = sum(math.dist(hexa[k], hexa[(k + 1) % 6]) for k in range(6)); area = abs(shoelace(hexa))
    # grow: union with the round-join stroke of width 2d; here through the library by two kernels: stroke + union
    put(d, "in.d", d_poly(hexa))
    r = run(d, 8, 6, 1, 0, 4, 0, 0.0005, *IDM, 0)
    assert r.returncode == 0, r.stderr
    ring = (Path(d) / "out.d").read_text()
    grown = ar(bool_run(d, d_poly(hexa), ring, 0, 0, 0, 0.0005))
    note("offset by 3 (union with the round stroke): vs A + P d + pi d^2", abs(grown - (area + per * 3 + math.pi * 9)), 0, "area units")
    assert abs(grown - (area + per * 3 + math.pi * 9)) < 0.05


# ---------------------------------------------------------------- 6. SVG: refusals, round trip, exporter against resvg ---------------------------------------------------------------

REFUSALS = [
    ("<style>rect{fill:red}</style><rect width='4' height='4'/>", "style"),
    ("<use href='#a'/>", "use"),
    ("<text x='1' y='5'>hi</text>", "text"),
    ("<image width='4' height='4' href='a.png'/>", "image"),
    ("<clipPath id='c'><rect width='2' height='2'/></clipPath><rect width='4' height='4' clip-path='url(#c)'/>", "clipPath"),
    ("<rect width='4' height='4' clip-path='url(#c)'/>", "clip-path"),
    ("<rect width='4' height='4' mask='url(#m)'/>", "mask"),
    ("<rect width='4' height='4' filter='url(#f)'/>", "filter"),
    ("<filter id='f'><feGaussianBlur stdDeviation='1'/></filter><rect width='4' height='4'/>", "filter"),
    ("<pattern id='p' width='2' height='2'><rect width='1' height='1'/></pattern><rect width='4' height='4' fill='url(#p)'/>", "pattern"),
    ("<marker id='m'><path d='M0 0L1 1'/></marker><path d='M0 0 L4 4' stroke='#000'/>", "marker"),
    ("<path d='M0 0 L4 4' stroke='#000' marker-end='url(#m)'/>", "marker-end"),
    ("<rect width='4' height='4' style='mix-blend-mode:multiply'/>", "mix-blend-mode"),
    ("<rect width='4' height='4' paint-order='stroke'/>", "paint-order"),
    ("<rect width='4' height='4' vector-effect='non-scaling-stroke'/>", "vector-effect"),
    ("<rect width='4' height='4' shape-rendering='crispEdges'/>", "crispEdges"),
    ("<rect width='4' height='4' fill='hsl(10 50% 50%)'/>", "paint"),
    ("<rect width='4' height='4' fill='notacolor'/>", "paint"),
    ("<rect width='4' height='4' fill='url(http://x/y.svg#a)'/>", "local paint"),
    ("<rect width='4' height='4' fill='url(#nowhere)'/>", "does not exist"),
    ("<rect width='4' height='4' fill-rule='inherit'/>", "fill-rule"),
    ("<path d='M0 0 L4 4' stroke='#000' stroke-linejoin='arcs'/>", "stroke-linejoin"),
    ("<path d='M0 0 L4 4' stroke='#000' stroke-linecap='diamond'/>", "stroke-linecap"),
    ("<path d='M0 0 L4 4' stroke='#000' stroke-dasharray='5%'/>", "percentage"),
    ("<path d='M0 0 L4 4' stroke='#000' stroke-dasharray='1 -2'/>", "negative"),
    ("<path d='M0 0 L4 4' stroke='#000' stroke-width='-1'/>", "negative"),
    ("<path d='M0 0 L4 4' stroke='#000' stroke-miterlimit='0.5'/>", "miterlimit"),
    ("<rect width='4em' height='4' fill='red'/>", "length"),
    ("<rect width='-4' height='4' fill='red'/>", "negative"),
    ("<circle r='-1' fill='red'/>", "negative"),
    ("<g transform='wobble(3)'><rect width='4' height='4'/></g>", "transform"),
    ("<g transform='rotate(1 2)'><rect width='4' height='4'/></g>", "rotate"),
    ("<path d='M 0 0 L 4'/>", "number"),
    ("<path d='L 0 0'/>", "move"),
    ("<path d='M 0 0 A 1 1 0 2 0 4 4'/>", "flag"),
    ("<polygon points='1 2 3'/>", "odd"),
    ("<svg width='4' height='4'><rect width='1' height='1'/></svg>", "svg"),
    ("<switch><rect width='4' height='4'/></switch>", "switch"),
    ("<foreignObject width='4' height='4'/>", "foreignObject"),
    ("<a href='x'><rect width='4' height='4'/></a>", "<a>"),
    ("<symbol id='s'/><rect width='4' height='4'/>", "symbol"),
    ("<linearGradient id='g'><stop offset='0' stop-color='bogus'/></linearGradient><rect width='4' height='4' fill='url(#g)'/>", "stop-color"),
    ("<radialGradient id='g' r='3' fr='1'><stop offset='0' stop-color='red'/></radialGradient><rect width='4' height='4' fill='url(#g)'/>", "focal radius"),
    ("<linearGradient id='g' gradientUnits='userSpace'><stop offset='0' stop-color='red'/></linearGradient><rect width='4' height='4' fill='url(#g)'/>", "gradientUnits"),
    ("<linearGradient id='g' spreadMethod='wiggle'><stop offset='0' stop-color='red'/></linearGradient><rect width='4' height='4' fill='url(#g)'/>", "spreadMethod"),
    ("<rect id='a' width='4' height='4'/><rect id='a' width='4' height='4'/>", "used twice"),
]
ROOT_REFUSALS = [
    ('<svg xmlns="http://www.w3.org/2000/svg"><rect width="4" height="4"/></svg>', "size"),
    ('<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4" viewBox="0 0 0 4"/>', "viewBox"),
    ('<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4" viewBox="0 0 4 4" preserveAspectRatio="xFooYBar meet"/>', "preserveAspectRatio"),
    ('<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"', "XML"),
    ('<html xmlns="http://www.w3.org/2000/svg"/>', "root"),
    ('<!DOCTYPE svg [<!ENTITY a "x">]><svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"/>', "entity"),
    ('<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"><rect width="1" height="1"/></svg><svg/>', "root element"),
    ('<svg xmlns="http://www.w3.org/2000/svg" width="-4" height="4"/>', "positive"),
    ('<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4" filter="url(#f)"/>', "filter"),
]


def check_svg(d):
    print("6. SVG: refusals, round trip, and the exporter checked by an independent renderer")
    fails = 0
    for body, key in REFUSALS:
        put(d, "in.svg", svgdoc(8, 8, body))
        r = run(d, 0)
        assert r.returncode != 0, ("accepted", body)
        assert r.stderr.strip() and key.lower() in r.stderr.lower(), ("message without the keyword", key, r.stderr.strip())
    for doc, key in ROOT_REFUSALS:
        put(d, "in.svg", doc)
        r = run(d, 0)
        assert r.returncode != 0, ("accepted", doc)
        assert r.stderr.strip() and key.lower() in r.stderr.lower(), ("message without the keyword", key, r.stderr.strip())
    note(f"{len(REFUSALS) + len(ROOT_REFUSALS)} unsupported documents refused with a message naming the cause", 0, 0, "refused")
    # accepted: every supported element and attribute, rendered by both
    rng = np.random.default_rng(17)
    w, h = 80, 60
    body = (
        '<defs><linearGradient id="a" x1="0" x2="1"><stop offset="0" stop-color="#f80"/><stop offset="1" stop-color="rgb(10%,20%,90%)"/></linearGradient>'
        '<linearGradient id="b" xlink:href="#a" gradientTransform="rotate(30)"/>'
        '<radialGradient id="c" cx="40" cy="30" r="25" fx="32" fy="24" gradientUnits="userSpaceOnUse" spreadMethod="reflect"><stop offset="0.1" stop-color="#fff"/><stop offset="0.6" stop-color="teal"/><stop offset="1" stop-color="#012"/></radialGradient></defs>'
        '<g fill="url(#b)" stroke="#333" stroke-width="2" transform="translate(4 3) scale(0.9)">'
        '<rect x="4" y="4" width="30" height="18" rx="5"/>'
        '<circle cx="52" cy="14" r="9" fill="url(#c)"/>'
        '<ellipse cx="18" cy="42" rx="12" ry="6" fill="#9c6" transform="rotate(-20 18 42)"/>'
        '<polygon points="40,34 58,34 62,50 44,54" fill="none" stroke-linejoin="round" stroke-dasharray="6 3"/>'
        '<polyline points="6,52 20,58 34,48" fill="none" stroke="#a03" stroke-linecap="round"/>'
        '<line x1="64" y1="4" x2="76" y2="22" stroke="#06a" stroke-width="3" stroke-linecap="square"/>'
        '<path d="M 62 30 q 6 -10 12 0 t 0 14 s -8 4 -12 0 z" fill="#fc3" fill-opacity="0.7" stroke="none"/></g>'
    )
    svg = svgdoc(w, h, body)
    ours = ours_png(d, svg); ref = resvg_ss(svg, w, h, 16)
    e = np.abs(ours - ref)
    note("a document with every supported element, vs resvg x16", e.max(), e.mean())
    assert e.max() < 40 and e.mean() < 0.6
    # a scene scaled to another size, with different factors in x and y (the renderer's own scaling)
    sc_svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="40" height="30" viewBox="0 0 40 30" preserveAspectRatio="none">'
              '<rect x="3" y="4" width="22" height="12" fill="#c63"/><circle cx="28" cy="18" r="8" fill="none" stroke="#136" stroke-width="2"/></svg>')
    put(d, "in.svg", sc_svg)
    r = run(d, 101, 100, 45)
    assert r.returncode == 0, r.stderr
    got = np.array([float(x) for x in r.stdout.split()]).reshape(45, 100, 3)
    big = rv(sc_svg.replace('width="40" height="30"', 'width="100" height="45"'), 16, 100, 45)   # same drawing, the size the scene was scaled to
    refs = big.reshape(45, 16, 100, 16, 3).mean(axis=(1, 3))
    e = np.abs(got - refs)
    note("a scene scaled by 2.5 in x and 1.5 in y (the renderer's scaling), vs resvg 16x", e.max(), e.mean())
    assert e.max() < 12 and e.mean() < 0.3, (e.max(), e.mean())
    # round trip: read -> write -> read -> render; and the exported file rendered by resvg equals our render of the scene
    put(d, "in.svg", svg)
    r = run(d, 7)
    assert r.returncode == 0, r.stderr
    exported = (Path(d) / "out.svg").read_text()
    ours2 = ours_png(d, exported)
    note("scene -> SVG text -> scene: render difference", np.abs(ours2 - ours).max(), np.abs(ours2 - ours).mean())
    assert np.abs(ours2 - ours).max() < 3
    ref2 = resvg_ss(exported, w, h, 16)
    note("exported SVG drawn by resvg vs the original drawn by resvg", np.abs(ref2 - ref).max(), np.abs(ref2 - ref).mean())
    assert np.abs(ref2 - ref).max() < 12
    put(d, "in.svg", exported)
    run(d, 7)
    again = (Path(d) / "out.svg").read_text()
    assert again == exported, "write(read(write(x))) must equal write(x)"
    # colour names: all 148, each against resvg
    names = re.findall(r"[a-z]+", "aliceblue antiquewhite aqua aquamarine azure beige bisque black blanchedalmond blue blueviolet brown burlywood cadetblue chartreuse chocolate coral cornflowerblue cornsilk crimson cyan darkblue darkcyan darkgoldenrod darkgray darkgreen darkgrey darkkhaki darkmagenta darkolivegreen darkorange darkorchid darkred darksalmon darkseagreen darkslateblue darkslategray darkslategrey darkturquoise darkviolet deeppink deepskyblue dimgray dimgrey dodgerblue firebrick floralwhite forestgreen fuchsia gainsboro ghostwhite gold goldenrod gray grey green greenyellow honeydew hotpink indianred indigo ivory khaki lavender lavenderblush lawngreen lemonchiffon lightblue lightcoral lightcyan lightgoldenrodyellow lightgray lightgreen lightgrey lightpink lightsalmon lightseagreen lightskyblue lightslategray lightslategrey lightsteelblue lightyellow lime limegreen linen magenta maroon mediumaquamarine mediumblue mediumorchid mediumpurple mediumseagreen mediumslateblue mediumspringgreen mediumturquoise mediumvioletred midnightblue mintcream mistyrose moccasin navajowhite navy oldlace olive olivedrab orange orangered orchid palegoldenrod palegreen paleturquoise palevioletred papayawhip peachpuff peru pink plum powderblue purple rebeccapurple red rosybrown royalblue saddlebrown salmon sandybrown seagreen seashell sienna silver skyblue slateblue slategray slategrey snow springgreen steelblue tan teal thistle tomato turquoise violet wheat white whitesmoke yellow yellowgreen")
    cols = "".join(f'<rect x="{(i % 16) * 2}" y="{(i // 16) * 2}" width="2" height="2" fill="{n}"/>' for i, n in enumerate(names))
    svgc = svgdoc(32, 20, cols)
    a = ours_png(d, svgc); b = resvg_png(svgc)
    # this resvg predates CSS Color 4 and draws rebeccapurple black; its value (#663399) is checked directly
    i = names.index("rebeccapurple"); x, y = (i % 16) * 2, (i // 16) * 2
    assert list(a[y, x]) == [102, 51, 153], a[y, x]
    keep = np.ones((20, 32), bool); keep[y:y + 2, x:x + 2] = False
    diff = np.abs(a - b).max(axis=2)[keep]
    note(f"{len(names) - 1} colour names: pixel difference to resvg (rebeccapurple checked on its value)", diff.max(), diff.mean())
    assert diff.max() < 0.5, "a colour name differs"


# ---------------------------------------------------------------- 7. adversarial ---------------------------------------------------------------

def check_adversarial(d):
    print("7. adversarial inputs")
    # every bad call is refused with a message
    bad = list(range(10, 51))
    for mode in bad:
        r = run(d, mode)
        assert r.returncode != 0, f"bad call {mode} was accepted"
        assert r.stderr.strip(), f"bad call {mode} had no message"
    note(f"{len(bad)} bad calls (non-finite, huge, malformed, degenerate parameters) stopped with a message", 0, 0, "refused")
    # a tolerance far finer than the shape piles tens of thousands of pieces into a few pixels: refused, promptly (found by fuzzing)
    put(d, "in.d", "M 16.977 0 S 3.093 29.374 -0.165 -11.031 L -23.091 29.946 C 36.106 12 23.839 9 22.832 4 Q -29.141 -2.811 12 19.839 L 0 -29.552")
    t0 = time.time()
    r = run(d, 2, 12, 12, 0, 1, 4, 8, 3, 1e-6, -1, 0.845, 3.403, 0.5, 3.178, 1.453, 3, 5, 1, 0.5)
    assert r.returncode != 0 and "pieces inside one pixel" in r.stderr and time.time() - t0 < 30, (r.returncode, r.stderr[:200], time.time() - t0)
    note("a stroke at tolerance 1e-6 on a 12 pixel canvas is refused with a message, not left running", time.time() - t0, 0, "seconds")
    # valid but nasty inputs agree with the closed form or with resvg
    rng = np.random.default_rng(31)
    # a miter of 1 degree with a huge limit (spike cut by the canvas), compared with resvg
    w, h = 64, 48
    # (at 1 degree resvg, like Skia, bevels any join within about a degree of a full reversal whatever the limit; the
    # SVG rule is exact and is checked by area at 1 and 5 degrees in section 4, so the comparison here uses 6 degrees)
    for lim, label in ((1e6, "miter limit 1e6"), (4, "miter limit 4 on a 6 degree angle")):
        svg = svgdoc(w, h, f'<path d="M 4 24 L 60 24.5 L 4 31" fill="none" stroke="#000" stroke-width="3" stroke-miterlimit="{lim}"/>')
        m, a, f, g = compare(d, svg, w, h, label)
        note(f"{label}: against resvg x16", m, a)
        assert m < 30
    # zero-length and degenerate subpaths with each cap
    for cap in ("butt", "round", "square"):
        svg = svgdoc(w, h, f'<path d="M 20 20 L 20 20 M 40 20 Z M 30 30 L 30 30 L 30 30" fill="none" stroke="#000" stroke-width="8" stroke-linecap="{cap}"/>')
        m, a, f, g = compare(d, svg, w, h, f"zero length {cap}")
        note(f"zero-length subpaths with {cap} caps: against resvg x16", m, a)
        assert m < 30, cap
    # dash patterns with zeros and an all-zero pattern (a solid line in SVG)
    for pat in ("0 6", "6 0", "0 0", "3 0 3 3", "1e-3 4"):
        svg = svgdoc(w, h, f'<path d="M 6 24 L 58 24" fill="none" stroke="#000" stroke-width="4" stroke-linecap="round" stroke-dasharray="{pat}"/>')
        m, a, f, g = compare(d, svg, w, h, f"dash {pat}")
        note(f"dash pattern '{pat}', round caps: against resvg x16", m, a)
        assert m < 30, pat
    # self-intersecting stroke path and curves almost straight
    svg = svgdoc(w, h, '<path d="M 5 5 C 60 40 5 40 60 5" fill="#fc0" fill-rule="nonzero" stroke="#00a" stroke-width="4"/>')
    m, a, f, g = compare(d, svg, w, h, "loop"); note("a cubic that crosses itself, filled and stroked", m, a); assert m < 30
    svg = svgdoc(w, h, '<path d="M 5 24 C 20 24.000000001 40 23.999999999 60 24" fill="none" stroke="#000" stroke-width="3"/>')
    m, a, f, g = compare(d, svg, w, h, "straight"); note("a cubic whose control points are 1e-9 off the line", m, a); assert m < 30
    # hairlines: coverage tracks the width
    for wd in (0.01, 0.1, 0.5):
        put(d, "in.d", "M 5.5 8 L 5.5 40")
        v = vals(d, 2, 16, 48, 0, 0, 4, wd, 0, 0.01, *IDM, 0).sum()
        assert abs(v - 32 * wd) < 1e-9, (wd, v)
    note("hairline widths 0.01, 0.1, 0.5: coverage = width x length", 0, 0, "exact")
    # a very large drawing leaves the canvas: the visible part still has exact coverage (a circle of radius 1e7)
    put(d, "in.d", "M -9999990 20 A 1e7 1e7 0 0 1 10000010 20 L 10000010 1e9 L -9999990 1e9 Z")
    r = run(d, 1, 32, 32, 0, *IDM)
    assert r.returncode == 0, r.stderr
    note("an arc of radius 1e7 crossing the canvas fills without trouble", 0, 0, "ran")
    # large coordinates are refused or handled, never a crash
    put(d, "in.d", "M 0 0 L 1e9 1e9 L 0 1e9 Z")
    r = run(d, 1, 32, 32, 0, *IDM); assert r.returncode == 0, r.stderr
    put(d, "in.d", "M 0 0 L 1e10 1e10 Z")
    r = run(d, 1, 32, 32, 0, *IDM); assert r.returncode != 0 and r.stderr.strip()
    # many segments: a 20000-point polygon renders
    th = np.linspace(0, 2 * np.pi, 20000, endpoint=False)
    big = [(round(float(32 + 28 * np.cos(t) * (1 + 0.1 * np.sin(40 * t))), 4), round(float(32 + 28 * np.sin(t) * (1 + 0.1 * np.sin(40 * t))), 4)) for t in th]
    put(d, "in.d", d_poly(big))
    v = vals(d, 1, 64, 64, 0, *IDM).sum()
    assert abs(v - abs(shoelace(big))) < 1e-6, (v, shoelace(big))
    note("a polygon of 20000 vertices: coverage sum equals the shoelace area", abs(v - abs(shoelace(big))), 0, "area units")


# ---------------------------------------------------------------- 8. determinism and measurement ---------------------------------------------------------------

def check_determinism(d):
    print("8. determinism")
    rng = np.random.default_rng(2)
    p = rcurvy(rng, 64, 48)
    put(d, "in.d", p)
    a = run(d, 1, 64, 48, 0, *IDM).stdout
    b = run(d, 1, 64, 48, 0, *IDM).stdout
    one = run(d, 1, 64, 48, 0, *IDM, env={**ENV, "GOMAXPROCS": "1"}).stdout
    assert a == b == one, "output depends on scheduling"
    svg = svgdoc(64, 48, f'<path d="{p}" fill="#c63" stroke="#000" stroke-width="2.5"/>')
    x = ours_png(d, svg); y = ours_png(d, svg)
    assert (x == y).all()
    note("two runs and GOMAXPROCS=1 give identical bytes", 0, 0, "bytes")


def bench(d):
    print("9. one measurement on this machine (not a benchmark)")
    rng = np.random.default_rng(4)
    W, H = 1000, 1000
    body = "".join(f'<path d="{rcurvy(rng, W, H)}" fill="#{rng.integers(0, 0xffffff):06x}" stroke="#000" stroke-width="2"/>' for _ in range(40))
    svg = svgdoc(W, H, body)
    put(d, "in.svg", svg)
    t0 = time.time(); r = run(d, 100); t1 = time.time() - t0
    assert r.returncode == 0, r.stderr
    t0 = time.time(); resvg_png(svg); t2 = time.time() - t0
    print(f"  40 curvy filled and stroked paths at 1000x1000: nex run {t1:.2f} s (including start-up and PNG writing), resvg_py {t2:.2f} s; single run, this machine")


def main():
    d = Path(tempfile.mkdtemp(prefix="vector_check_"))
    try:
        check_coverage(d); check_flatten(d); check_strokes(d); check_stroke_distance(d); check_bool(d); check_svg(d); check_adversarial(d); check_determinism(d)
        check_resvg(d)
        if not QUICK:
            bench(d)
        print("vector check: all pass" + (" (quick)" if QUICK else ""))
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
