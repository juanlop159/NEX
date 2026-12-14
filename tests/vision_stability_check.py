"""Test bounded temporal mixing against a direct RGB oracle and real job receipts."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from film_test_io import read, write

TOOLS = Path(__file__).resolve().parents[1]/"tools"


def expected(current, previous, w, h, cap, blocked):
    result = bytearray(current)
    count = 0
    for pixel in range(w*h):
        if pixel in blocked:
            continue
        y, x = divmod(pixel, w)
        start = 3*((2*y)*(2*w)+2*x)
        sites = [start, start+3, start+6*w, start+6*w+3]
        pairs = []
        alpha = cap
        for c in range(3):
            a, b = [[im[k+c] for k in sites] for im in (current, previous)]
            assert sum(a)%4 == sum(b)%4 == 0
            delta = (sum(a)-sum(b))//4
            diff = max(abs(x-y-delta) for x, y in zip(a, b))
            alpha = min(alpha, 48-4*abs(delta), 96-diff)
            pairs.append((a, b))
        if alpha <= 0:
            continue
        count += 1
        for c, (a, b) in enumerate(pairs):
            center = sum(a)//4
            if center in (0, 255):
                continue
            # Blend deviations directly, without a Haar transform.
            ac = [256*((64-alpha)*(v-center)+alpha*(z-sum(b)//4)) for v, z in zip(a, b)]
            q = max(16384, (max(ac)+254-center)//(255-center), (center-1-min(ac))//center)
            vals = [center+r//q for r in ac]
            for k in sorted(range(4), key=lambda k: -(ac[k]%q))[:sum(a)-sum(vals)]:
                vals[k] += 1
            assert sum(vals) == sum(a)
            for k, value in zip(sites, vals):
                result[k+c] = value
    return bytes(result), count


def check(root, exe):
    def run(*cmd, fail=False):
        p = subprocess.run(cmd, cwd=root, timeout=180, capture_output=True)
        assert (p.returncode != 0) == fail, (p.stdout, p.stderr)
        return p.stdout

    rng = random.Random(514)
    w, h = 12, 10
    key = bytes(rng.randrange(22, 232) for _ in range(12*w*h))
    write(root/"train.png", 2*w, 2*h, key)
    run(exe, "run", TOOLS/"vision_detail_train.nex", "0", str(2*w), str(2*h), "100")
    src, guides = root/"source", root/"guides"
    src.mkdir()
    guides.mkdir()
    for t in (0, 3):
        write(guides/f"reference_{t:03}.png", 2*w, 2*h, key)
    (guides/"cut_005").touch()
    masks = [{0, 1, 23}, {3, 12, 30}, set(), set(), set(), set()]
    for t in range(6):
        low = bytearray()
        for i in range(w*h):
            y, x = divmod(i, w)
            for c in range(3):
                j = 3*((2*y)*(2*w)+2*x)+c
                v = (sum(key[j+z] for z in (0, 3, 6*w, 6*w+3))+2)//4
                low.append((255 if c else 0) if t == 1 and i == 50 else v+rng.randrange(-4, 5))
        write(src/f"frame_{t:03}.png", w, h, low)
        if masks[t]:
            write(guides/f"protect_{t:03}.png", w, h,
                  [255 if i in masks[t] else 0 for i in range(w*h) for _ in range(3)])

    driver = [sys.executable, "-B", TOOLS/"vision_detail_sequence.py", "--nex", exe,
              "--source", src, "--guides", guides, "--model", root/"detail.json", "--strength", "32"]
    normal, stable = root/"normal", root/"stable"
    run(*driver, "--out", normal)
    args = [*driver, "--out", stable, "--stability", "32"]
    run(*args, "--limit", "2")
    stamp = (stable/"frame_001.png").stat().st_mtime_ns
    run(*driver, "--out", stable, "--resume", "--stability", "31", fail=True)
    run(*driver, "--out", stable, "--resume", fail=True)
    assert not (stable/"frame_002.png").exists()
    run(*args, "--resume")
    assert (stable/"frame_001.png").stat().st_mtime_ns == stamp
    diffs = 0
    for i in range(6):
        name = f"frame_{i:03}.png"
        raw = read(normal/name, 2*w, 2*h)
        got = read(stable/name, 2*w, 2*h)
        if i in (0, 3, 5):
            assert got == raw
        else:
            want, n = expected(raw, last, w, h, 32, masks[i] | masks[i-1])
            assert got == want and n > 0
            diffs += sum(a != b for a, b in zip(got, raw))
        last = got
    assert diffs > 0

    for old, new in ((0, 1), (1, 2)):
        a = read(normal/f"frame_{new:03}.png", 2*w, 2*h)
        b = read(normal/f"frame_{old:03}.png", 2*w, 2*h)
        write(root/"previous.png", 2*w, 2*h, b)
        write(root/"detail.png", 2*w, 2*h, a)
        for i, name in ((old, "previous-mask.png"), (new, "protect.png")):
            write(root/name, w, h, [255 if j in masks[i] else 0 for j in range(w*h) for _ in range(3)])
        want, n = expected(a, b, w, h, 17, masks[old] | masks[new])
        for route in ("run", "interpret"):
            cmd = [exe, route, TOOLS/"vision_stability.nex"]
            opts = [str(w), str(h), "17", "1", "1"]
            assert json.loads(run(*cmd, "-1", *opts))["stabilized"] == 0
            assert json.loads(run(*cmd, "0", *opts))["stabilized"] == n
            assert read(root/"stable.png", 2*w, 2*h) == want
            run(*cmd, "0", str(w), str(h), "33", "1", "1", fail=True)
            assert read(root/"stable.png", 2*w, 2*h) == want
    print("PASS causal stability: direct RGB oracle, masks across time, cut and new-key reset, "
          f"verified resume, {diffs} changed bytes, 6 refusals")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("nex", type=Path)
    with TemporaryDirectory() as d:
        check(Path(d), p.parse_args().nex.resolve(strict=True))
