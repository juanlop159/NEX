"""PLATE 007: the sheet must be exactly what art/sketch/plate7.nex draws today, from numbers a real run produced.

Three executions have to tell the same story:
  1. art/sketch/plate7_probe.nex compiled by the bootstrap compiler and run natively (real mmap): the
     measurements the sheet is built on. They are kept in art/sketch/plate7.measure; this test
     regenerates them and the committed file must be identical (python3 tests/plate7_art.py --measure
     rewrites it).
  2. The same probe on the hosted VM, inside plate7.nex while it draws: every record but the reservation
     must equal the native one or the sheet refuses to be drawn. What the sheet prints must equal the
     native run line by line.
  3. A Python model that shares nothing with NEX predicts the rounding, the limit after every call, the
     refusals and the heap capacities, and the reservation must be the loader's 1 GiB + 512 MiB.
Two native processes also end on a trap (one byte past the limit, a read after release); each has a control
that does not trap. Apple Silicon only for the pixel comparison; the measurements are checked on every
platform that can run the native binaries.

Usage: python3 tests/plate7_art.py [--measure]      (NEXC=<seed compiler> skips the bootstrap)
"""
import hashlib
import os
import pathlib
import platform
import signal
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from nexvm_native import png_pixels  # noqa: E402
import bootstrap_native as bn  # noqa: E402
import heap_check as hc  # noqa: E402

MEASURE = ROOT / "art" / "sketch" / "plate7.measure"
G = 65536
TRAPS = [
    ("native trap past the limit", "return ld8(m, sys_limit(m));", "return ld8(m, sys_limit(m) - 1);"),
    ("native trap after release",
     "let a = sys_map(m, 65536); st8(m, a, 7); sys_unmap(m, a, 65536); return ld8(m, a);",
     "let a = sys_map(m, 65536); st8(m, a, 7); return ld8(m, a) - 7;"),
]


def pixels(path):
    width, height, rgb = png_pixels(path.read_bytes())
    return hashlib.sha256(struct.pack(">II", width, height) + rgb).hexdigest()


def native_lines(nexc, work):
    sk = ROOT / "art" / "sketch"
    exe = work / "plate7_native"
    r = bn.compile_program(nexc, bn.HOST_TARGET, exe, [sk / "plate7_native.nex"])
    assert r.returncode == 0, r.stderr
    run = bn.run_native(exe)
    assert run.returncode == 0, run.stderr
    lines = run.stdout.decode().splitlines()
    for i, (name, trap, control) in enumerate(TRAPS):
        for kind, body in (("control", control), ("trap", trap)):
            src = work / f"p7{kind}{i}.nex"
            src.write_text("fn main() {\n  let m = mem_new();\n  " + body + "\n}\n")
            out = work / f"p7{kind}{i}"
            r = bn.compile_program(nexc, bn.HOST_TARGET, out, [src])
            assert r.returncode == 0, (body, r.stderr)
            rc = bn.run_native(out).returncode
            if kind == "control":
                assert rc == 0, f"control of '{name}' must not trap: {rc}"
            else:
                assert rc in bn.TRAP, f"'{name}' must end on SIGTRAP: {rc}"
        lines.append(f"{name} = {int(signal.SIGTRAP)}")
    return lines


def model(vals):
    """What the contract says every record must be, from the page-granule rules alone."""
    def round_up(n):
        return (n + G - 1) // G * G

    want = {"arena at start": bn.MEM, "reservation above the arena": bn.WIN}
    for n in (1, 65535, 65536, 65537, 131073, 200000):
        want[f"round {n}"] = round_up(n)
    ceiling = 524288
    want["ceiling set"] = ceiling
    limit = 0
    stack = []                     # (offset, granted size)

    def mp(name, n):
        nonlocal limit
        if n <= 0:
            r = -22
        elif round_up(n) > ceiling - limit:
            r = -12
        else:
            r = limit
            stack.append((limit, round_up(n)))
            limit += round_up(n)
        want[f"{name} result"], want[f"{name} limit"] = r, limit
        return r

    def fr(name, off, n):
        nonlocal limit
        if n <= 0 or off + round_up(n) != limit or not stack or stack[-1][0] != off:
            r = -22
        else:
            r = 0
            stack.pop()
            limit = off
        want[f"{name} result"], want[f"{name} limit"] = r, limit
        return r

    a = mp("map 1", 1)
    b = mp("map 65536", 65536)
    c = mp("map 65537", 65537)
    mp("map 0", 0)
    mp("map -5", -5)
    mp("map max i64", (1 << 63) - 1)
    mp("map room+1", ceiling - limit + 1)
    fr("free a", a, 65536)
    fr("free c short", c, 65536)
    fr("free c", c, 65537)
    fr("free b", b, 65536)
    fr("free a again", a, 1)
    want.update({"written word": 123456789, "remapped at the same offset": 0, "word after remap": 0, "byte after remap": 0,
                 "granules until refusal": ceiling // G, "limit at the ceiling": ceiling, "map at the ceiling": -12,
                 "limit after release": 0})
    opened = []

    def ho(name, size):
        nonlocal limit
        if size >= 1 << 40:
            ok = False
        else:
            ok = round_up(size + 64) <= ceiling - limit
        if ok:
            opened.append((name, limit))
            limit += round_up(size + 64)
        want[f"{name} granted"], want[f"{name} limit"] = int(ok), limit
        return ok

    def hc_(name, which):
        nonlocal limit
        if opened and opened[-1][0] == which:
            _, off = opened.pop()
            limit = off
            r = 0
        else:
            r = -22
        want[f"{name} result"], want[f"{name} limit"] = r, limit

    for name, size, n in (("heap 1", 150000, 1000), ("heap 2", 100000, 600), ("heap 3", 40000, 200)):
        ho(name, size)
        want[f"{name} nodes found"] = n
        want[f"{name} sum"] = n * (n + 1) // 2
        want[f"{name} space bytes"] = hc.space_for(size, 4)
    ho("heap 4", 200000)
    hc_("close 1 first", "heap 1")
    hc_("close 2 first", "heap 2")
    hc_("close 3", "heap 3")
    hc_("close 2", "heap 2")
    hc_("close 1", "heap 1")
    ho("heap 600000", 600000)
    ho("heap 1 TiB", 1 << 40)
    ho("heap 2^62", 1 << 62)
    size, tries = 4194304, 1
    while round_up(size + 64) > ceiling - limit:
        size //= 2
        tries += 1
    want["backoff tries"], want["backoff size"] = tries, size
    want["backoff limit"] = round_up(size + 64)
    want["limit at the end"] = 0
    for k, v in want.items():
        assert vals[k] == v, f"{k}: the model says {v}, the run says {vals[k]}"
    # the collector did real work, and the live data always fits its semispace
    for n in (1, 2, 3):
        assert vals[f"heap {n} collections"] >= 3, (n, vals[f"heap {n} collections"])
        assert 0 < vals[f"heap {n} live bytes"] < vals[f"heap {n} space bytes"], n
    return len(want)


def main():
    write = "--measure" in sys.argv
    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(tmp)
        if os.environ.get("NEXC"):
            nexc = pathlib.Path(os.environ["NEXC"])
        else:
            nexc, digest = bn.bootstrap(work / "boot")
        fresh_lines = native_lines(nexc, work)
    vals = {}
    for line in fresh_lines:
        name, v = line.split(" = ")
        assert name not in vals, name
        vals[name] = int(v)
    checked = model(vals)
    if write:
        MEASURE.write_text("\n".join(fresh_lines) + "\n")
        print(f"wrote {MEASURE.relative_to(ROOT)}: {len(fresh_lines)} records")
    assert MEASURE.read_text() == "\n".join(fresh_lines) + "\n", \
        "art/sketch/plate7.measure is stale: run python3 tests/plate7_art.py --measure"

    asset = ROOT / "assets" / "plate-007.png"
    env = dict(os.environ, NEX_NO_UPDATE="1")
    r = subprocess.run([bn.NEX, "run", "art/sketch/plate7.nex"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stderr
    out = r.stdout.splitlines()
    assert out[: len(fresh_lines)] == fresh_lines, "the sheet printed numbers the native run did not produce"
    agree = out[len(fresh_lines)]
    n_vm = sum(1 for k in vals if not k.startswith("native trap")) - 2
    assert agree == f"agree {n_vm} of {n_vm}", agree
    fresh = ROOT / "plate7.png"
    try:
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            assert struct.unpack(">II", asset.read_bytes()[16:24]) == (1600, 1000)
            assert pixels(fresh) == pixels(asset), "assets/plate-007.png is stale: run art/sketch/plate7.nex and move plate7.png to assets/plate-007.png"
    finally:
        if fresh.exists():
            fresh.unlink()
    print(f"PASS PLATE 007: assets/plate-007.png is what art/sketch/plate7.nex draws; {len(fresh_lines)} records, "
          f"{agree} between the hosted VM and the native run, {checked} against an independent model")


main()
