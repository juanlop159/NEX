#!/usr/bin/env python3
"""Mutation testing of the VECTOR kernels, by hand-written mutants.

Each mutant is one deliberate fault of the kind a reviewer would try first (a flipped sign, a swapped comparison, a dropped term, an
off-by-one, a wrong constant, a missing case) applied to a copy of cmd/nex/studio_vector*.go or lib/vector.nex. The copy is built and
both suites run on it: tests/vector.nex (references written in NEX) and tests/vector_check.py --quick (numpy, matplotlib, resvg).
A mutant is CAUGHT when either suite fails; one that passes both SURVIVES, and a survivor means a check is missing.

    python3 tests/vector_mutate.py            run every mutant (about 20 minutes)
    python3 tests/vector_mutate.py --list     only check that every mutation matches the source exactly once
    python3 tests/vector_mutate.py --equivalent   also run the mutants argued to be equivalent (they are expected to survive)
    python3 tests/vector_mutate.py 3 17       run mutants 3 and 17

Not part of CI (it is slow); the result of the last run is recorded in docs/STUDIO.md.
"""
import concurrent.futures, os, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GO = shutil.which("go") or "go"
V = "cmd/nex/studio_vector.go"; R = "cmd/nex/studio_vector_raster.go"; S = "cmd/nex/studio_vector_stroke.go"
B = "cmd/nex/studio_vector_bool.go"; G = "cmd/nex/studio_vector_svg.go"; L = "lib/vector.nex"

M = [  # (file, old, new, what)
 (V, "r[4] = -(r[0]*m[4] + r[2]*m[5])", "r[4] = (r[0]*m[4] + r[2]*m[5])", "matrix inverse: sign of the translation"),
 (V, "sx, sy = q+r, q-r", "sx, sy = q+r, q+r", "svd: second singular value"),
 (V, "		co = -co\n", "		co = co\n", "arc centre: sign of the centre offset"),
 (V, "	if !sweep && dt > 0 {", "	if !sweep && dt < 0 {", "arc: sweep direction (negative)"),
 (V, "	if sweep && dt < 0 {", "	if sweep && dt > 0 {", "arc: sweep direction (positive)"),
 (V, "		nsweep = !sweep\n", "		nsweep = sweep\n", "arc transform: a reflection keeps the sweep flag"),
 (V, "	} else if t > 1 {\n		t = 1\n", "	} else if t > 2 {\n		t = 1\n", "distance to a segment: not clamped at the far end"),
 (V, "(distSeg(s.b, s.a, s.d) <= f.tol && distSeg(s.c, s.a, s.d) <= f.tol) {\n			if", "(distSeg(s.b, s.a, s.d) <= f.tol || distSeg(s.c, s.a, s.d) <= f.tol) {\n			if", "flatten: one control point near the chord is enough"),
 (V, "f.cubic(p0, lerpPt(p0, p1, 2.0/3), lerpPt(p2, p1, 2.0/3), p2)", "f.cubic(p0, lerpPt(p0, p1, 0.5), lerpPt(p2, p1, 0.5), p2)", "quadratic elevation constant"),
 (V, "step = 2 * math.Acos(1-f.tol/rmax)", "step = 4 * math.Acos(1-f.tol/rmax)", "arc flatten: step twice too large"),
 (V, "		tu = tol / sc\n", "		tu = tol * sc\n", "flatten under a matrix: tolerance scaled the wrong way"),
 (V, "	B := 2*(c-b) - 2*(b-a)", "	B := 2*(c-b) + 2*(b-a)", "bounds: derivative root"),
 (V, "cands := []float64{math.Atan2(-a.ry*s, a.rx*c), math.Atan2(a.ry*c, a.rx*s)}", "cands := []float64{math.Atan2(a.ry*s, a.rx*c), math.Atan2(a.ry*c, a.rx*s)}", "bounds of an arc: extremum angle"),
 (V, "area += s / 2\n			cur = e", "area += s\n			cur = e", "area of a Bezier: factor 2"),
 (V, "c1 = vpt{2*cur.x - lastC.x, 2*cur.y - lastC.y}", "c1 = vpt{lastC.x, lastC.y}", "path text: smooth cubic reflection"),
 (V, "				if n > 1 && f.cur.pts[n-1] == f.cur.pts[0] {", "				if false && n > 1 && f.cur.pts[n-1] == f.cur.pts[0] {", "flatten: a closed ring keeps its repeated end point"),
 (R, "	return w&1 != 0\n", "	return w != 0\n", "even-odd rule is non-zero"),
 (R, "		return w != 0\n	}\n	return w&1", "		return w > 0\n	}\n	return w&1", "non-zero rule counts positive windings only"),
 (R, "	k.events = append(k.events, vev{y0, d}, vev{y1, -d})", "	k.events = append(k.events, vev{y0, d}, vev{y1, d})", "base winding: the end event does not cancel"),
 (R, "		if xa >= 0 {\n			a, b = y0, yb // it ends there instead\n		}\n", "", "left of the canvas: a piece that ends there"),
 (R, "		total += (gl + gr) / 2 * (yb - ya)", "		total += gl * (yb - ya)", "coverage: trapezoid rule replaced by the left end"),
 (R, "			if y > lo && y < hi {\n				ys = append(ys, y)", "			if false && y > lo && y < hi {\n				ys = append(ys, y)", "coverage: crossings inside a pixel are not cut"),
 (R, "		c := (p.y1 - p.y0) * (1 - (p.x0+p.x1)/2)", "		c := (p.y1 - p.y0) * ((p.x0 + p.x1) / 2)", "single-edge fast path: wrong side"),
 (R, "				c += s.y1 - s.y0\n", "				c += 1\n", "pixels between edges: the base height"),
 (R, "		ya, yb := math.Max(e.y0, fr), math.Min(e.y1, fr+1)", "		ya, yb := e.y0, math.Min(e.y1, fr+1)", "rows: an edge is not clipped at the top of the row"),
 (R, "	i := sort.Search(n, func(i int) bool { return st[i].off > t }) - 1", "	i := sort.Search(n, func(i int) bool { return st[i].off >= t }) - 1", "gradient: a hard stop picks the earlier colour"),
 (R, "		if u > 1 {\n			u = 2 - u\n		}", "		if u > 1 {\n			u = 1 - u\n		}", "reflect spread"),
 (R, "		t = (b - sq) / a", "		t = (b + sq) / a", "radial gradient: wrong root"),
 (R, "		t = ((q.x-p.x1)*dx + (q.y-p.y1)*dy) / (dx*dx + dy*dy)", "		t = ((q.x-p.x1)*dx + (q.y-p.y1)*dy) / math.Sqrt(dx*dx+dy*dy)", "linear gradient: normalisation"),
 (R, "	case 2:\n		return x * y\n	case 3:", "	case 2:\n		return x + y\n	case 3:", "blend mode multiply"),
 (R, "			al := c * op * col[3]", "			al := c * col[3] + 0*op", "fill: opacity ignored"),
 (R, "				if al >= 1 {\n					row[x*3+ch] = t\n				} else {\n					row[x*3+ch] = d + (t-d)*al\n				}", "				row[x*3+ch] = d + (t-d)*al*0.999", "compositing: a covered pixel is not the paint"),
 (R, "	p.inv = inv", "	p.inv = m\n	_ = inv", "gradient matrix not inverted"),
 (S, "	nx, ny := -d.y*s.h, d.x*s.h\n	s.poly([]vpt{{a.x + nx", "	nx, ny := d.y*s.h, d.x*s.h\n	s.poly([]vpt{{a.x + nx", "stroke: segment normal"),
 (S, "		if ratio <= s.miter {", "		if ratio >= s.miter {", "miter limit comparison"),
 (S, "			k := 1 / (1 + dot)", "			k := 1 / (1 - dot)", "miter point"),
 (S, "	sg := 1.0\n	if cross > 0 {\n		sg = -1\n	}", "	sg := 1.0\n	if cross < 0 {\n		sg = -1\n	}", "join on the inner side"),
 (S, "		hx, hy := u.x*s.h, u.y*s.h\n", "		hx, hy := 0.0, 0.0\n", "square cap does not extend"),
 (S, "		s.poly(s.arcPoints(p, a0, -math.Pi, 2))", "		s.poly(s.arcPoints(p, a0, math.Pi, 2))", "round cap on the wrong side"),
 (S, "		for l-pos > remain {", "		for l-pos >= remain {", "dash: a dash that would start exactly at the end of the path is drawn"),
 (S, "		if len(pat)%2 == 1 {\n			pat = append(pat, dashes...)\n		}", "", "dash array of odd length is not repeated"),
 (S, "		if first.atStart && last.atEnd {", "		if false && first.atStart && last.atEnd {", "closed path: last and first dash are not joined"),
 (S, "	s := &vstroker{h: width / 2,", "	s := &vstroker{h: width,", "stroke: half width"),
 (S, "		s.step = 2 * math.Acos(1-tu/s.h)", "		s.step = 2 * math.Acos(1+tu/s.h)", "round pieces: step from the tolerance"),
 (S, "	if a > 0 {\n		for i, q := range p {", "	if true {\n		for i, q := range p {", "pieces are not all positively oriented"),
 (S, "		if !closed && !zero {", "		if !closed {", "a zero-length segment draws a dot"),
 (B, "		return x && !y\n", "		return x || !y\n", "boolean difference"),
 (B, "	return x != y\n", "	return x || y\n", "boolean xor"),
 (B, "					if r { // interior to the right: walk downward", "					if !r { // interior to the right: walk downward", "boolean boundary orientation"),
 (B, "n > 0 && out[n-1].r == l && out[n-1].topEdge == b {", "n > 0 && out[n-1].r == l && out[n-1].topEdge != b {", "horizontal pieces merge across sides"),
 (B, "			if o1*o2 < 0 && o3*o4 < 0 {", "			if o1*o2 < 0 || o3*o4 < 0 {", "crossing test accepts a single side"),
 (B, "	s := bseg{x0, y0, x1, y1, tag, 1}\n		if y0 > y1 {\n			s = bseg{x1, y1, x0, y0, tag, -1}", "	s := bseg{x0, y0, x1, y1, tag, 1}\n		if y0 > y1 {\n			s = bseg{x1, y1, x0, y0, tag, 1}", "winding sign of upward edges"),
 (B, "			if (math.Abs(cross) <= ln && dot > 0) || (c == a) {", "			if (math.Abs(cross) <= ln*0 && dot > 0) || (c == a) {", "collinear vertices are kept"),
 (G, "				v[i] = float64(x * 17)", "				v[i] = float64(x * 16)", "svg: short hex colour"),
 (G, "			t = vmat{c, sn, -sn, c, 0, 0}", "			t = vmat{c, -sn, sn, c, 0, 0}", "svg: rotate direction"),
 (G, "		m = vmat{bbox.x1 - bbox.x0, 0, 0, bbox.y1 - bbox.y0, bbox.x0, bbox.y0}", "		m = vmat{bbox.y1 - bbox.y0, 0, 0, bbox.x1 - bbox.x0, bbox.x0, bbox.y0}", "svg: objectBoundingBox matrix"),
 (G, "		case \"evenodd\":\n			st.fillRule = 1", "		case \"evenodd\":\n			st.fillRule = 0", "svg: fill-rule evenodd"),
 (G, "		ctm = vmat{sx, 0, 0, sy, tx - vb[0]*sx, ty - vb[1]*sy}", "		ctm = vmat{sx, 0, 0, sy, tx + vb[0]*sx, ty + vb[1]*sy}", "svg: viewBox origin"),
 (G, "			s := math.Min(sx, sy)\n			if slice {\n				s = math.Max(sx, sy)\n			}", "			s := math.Max(sx, sy)\n			if slice {\n				s = math.Min(sx, sy)\n			}", "svg: meet and slice swapped"),
 (G, "		sp := []string{\"pad\", \"reflect\", \"repeat\"}[int(p[7])]", "		sp := []string{\"pad\", \"repeat\", \"reflect\"}[int(p[7])]", "svg writer: spread names"),
 (G, "			cctm = ctm.mul(svgTransform(t))", "			cctm = svgTransform(t).mul(ctm)", "svg: order of nested transforms"),
 (L, "  let g = vx_mul(m, vx_m(p[1], p[2], p[3], p[4], p[5], p[6]));", "  let g = vx_mul(vx_m(p[1], p[2], p[3], p[4], p[5], p[6]), m);", "lib: paint matrix order"),
 (L, "      img = img_blend(saved, img, 0, op);", "      img = img_blend(img, saved, 0, op);", "lib: group opacity direction"),
 (L, "  let k = vx_scale(w / scene[0], h / scene[1]);", "  let k = vx_scale(h / scene[1], w / scene[0]);", "lib: scene scale"),
 (L, "  return vx_m(a[0] * b[0] + a[2] * b[1], a[1] * b[0] + a[3] * b[1],", "  return vx_m(a[0] * b[0] + a[1] * b[1], a[1] * b[0] + a[3] * b[1],", "lib: matrix product"),
 (L, "  let a = m[3] / d; let b = 0 - m[1] / d;", "  let a = m[3] / d; let b = m[1] / d;", "lib: inverse matrix"),
 (L, "  if d > 0 { return vec_bool(path, 0, ring, 0, 0, vx_tol()); }", "  if d > 0 { return vec_bool(path, 0, ring, 0, 2, vx_tol()); }", "lib: offset outward"),
]


# Mutants that were run, survived, and are argued to be equivalent (not defects of the checks). Run with --equivalent.
#   Dropping the cancellation of opposite coincident edges in the boolean boundary changes nothing observable: such a pair
#   closes a loop of two vertices, which the loop assembly drops, or sits on a longer loop as an out-and-back spike, which
#   bsimplify removes. It is kept in the code as a cheap guard. Measured: union and xor of squares sharing an edge, in both
#   operand orders, give the same path with and without it.
EQUIVALENT = [
 (B, "		if count[rk] > 0 {", "		if false && count[rk] > 0 {", "opposite coincident edges are not cancelled (equivalent: see above)"),
]


ALL = []


def apply(work, file, old, new):
    p = work / file
    s = p.read_text()
    assert s.count(old) == 1, f"{file}: pattern occurs {s.count(old)} times: {old[:70]!r}"
    p.write_text(s.replace(old, new))


def one(i):
    file, old, new, what = ALL[i]
    with tempfile.TemporaryDirectory(prefix="vmut_") as t:
        work = Path(t) / "repo"
        (work / "cmd").mkdir(parents=True)
        shutil.copytree(ROOT / "cmd" / "nex", work / "cmd" / "nex")
        shutil.copytree(ROOT / "lib", work / "lib")
        shutil.copytree(ROOT / "tests", work / "tests", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(ROOT / "go.mod", work / "go.mod")
        apply(work, file, old, new)
        exe = work / "nex"
        b = subprocess.run([GO, "build", "-o", str(exe), "./cmd/nex"], cwd=work, capture_output=True, text=True)
        if b.returncode != 0:
            return i, "BUILD FAILED", b.stderr.strip()[:300]
        env = {**os.environ, "NEX_NO_UPDATE": "1", "NEX": str(exe)}
        try:
            r = subprocess.run([str(exe), "run", str(work / "tests" / "vector.nex")], cwd=work, capture_output=True, text=True, env=env, timeout=600)
        except subprocess.TimeoutExpired:
            return i, "caught", "tests/vector.nex timed out"
        if r.returncode != 0:
            return i, "caught", "vector.nex: " + (r.stderr.strip().splitlines() or ["?"])[-1][:110]
        try:
            r = subprocess.run([sys.executable, str(work / "tests" / "vector_check.py"), "--quick"], cwd=work, capture_output=True, text=True, env=env, timeout=900)
        except subprocess.TimeoutExpired:
            return i, "caught", "vector_check.py timed out"
        if r.returncode != 0:
            return i, "caught", "vector_check: " + (r.stderr.strip().splitlines() or ["?"])[-1][:110]
        return i, "SURVIVED", what


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ALL[:] = M + (EQUIVALENT if "--equivalent" in sys.argv else [])
    for i, (f, old, new, what) in enumerate(ALL):
        s = (ROOT / f).read_text()
        assert s.count(old) == 1, f"mutant {i} ({what}): pattern occurs {s.count(old)} times in {f}: {old[:80]!r}"
    print(f"{len(ALL)} mutants, every pattern matches the source exactly once")
    if "--list" in sys.argv:
        return
    todo = [int(a) for a in args] or list(range(len(ALL)))
    caught = survived = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for i, status, info in ex.map(one, todo):
            print(f"{i:3d} {status:<13} {ALL[i][3]:<62} {info if status != 'SURVIVED' else ''}", flush=True)
            if status == "caught": caught += 1
            else: survived += 1
    print(f"mutants caught {caught}, survived or failed to build {survived}, of {len(todo)}")
    sys.exit(1 if survived else 0)


if __name__ == "__main__":
    main()
