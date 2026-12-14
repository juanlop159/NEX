"""Independent spatial + reference oracle, including negative controls."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

from film_test_io import read, write
from vision_detail_check import render

TOOLS = Path(__file__).resolve().parents[1]/"tools"


def block(w, x, y, c):
    start = 3*(y*2*w+x)+c
    return [start, start+3, start+6*w, start+6*w+3]


def mean(key, w, x, y):
    return tuple((sum(key[i] for i in block(w, x, y, c))+2)//4 for c in range(3))


def light(rgb):
    return rgb[0]+2*rgb[1]+rgb[2]


def oracle(low, key, mask, w, h, model, radius, strength):
    base = render(low, w, h, model, 1)
    out, reuse = bytearray(base), bytearray(3*w*h)
    valid = {(x, y): mean(key, w, x, y) for x in range(2*w-1) for y in range(2*h-1)}
    matched = moved = kept = 0
    for by in range(0, h, 8):
        for bx in range(0, w, 8):
            pts = [(x, y, 3*(w*y+x)) for x in range(bx, min(w, bx+8))
                   for y in range(by, min(h, by+8)) if not mask[w*y+x]]
            samples = [(2*x, 2*y, light(low[k:k+3])) for x, y, k in pts if x % 2 and y % 2]
            scores = []
            for dx in range(-radius, radius+1):
                for dy in range(-radius, radius+1):
                    differences = [abs(l-light(valid[x+dx, y+dy])) for x, y, l in samples
                                   if (x+dx, y+dy) in valid]
                    if len(differences) >= max(4, len(samples)/2):
                        scores.append((int(sum(differences)/len(differences)+0.5), dx, dy))
            if not scores or not strength:
                continue
            scores.sort()
            best, dx, dy = scores[0]
            second = scores[1][0] if len(scores) > 1 else 2048
            weight = min(64, (48-best)*2, 8*(second-best))
            if weight <= 0:
                continue
            matched += 1
            for x, y, k in pts:
                at = (2*x+dx, 2*y+dy)
                if at not in valid:
                    continue
                err = max(abs(a-b) for a, b in zip(low[k:k+3], valid[at]))
                alpha = strength*min(weight, 8*(12-err))//64
                if alpha <= 0:
                    continue
                kept += 1
                moved += int(bool(dx or dy))
                reuse[k:k+3] = bytes([(255*alpha+32)//64])*3
                for c in range(3):
                    center = low[k+c]
                    ids = block(w, 2*x, 2*y, c)
                    ref = block(w, *at, c)
                    v = [alpha*key[b]+(64-alpha)*base[a] for a, b in zip(ids, ref)]
                    # Directly center the four samples, without the NEX Haar transform.
                    residual = [(4*z-sum(v))*64 if 0 < center < 255 else 0 for z in v]
                    den = max(16384, -(-max(residual)//max(1, 255-center)),
                              -(min(residual)//max(1, center)))
                    values = [center+z//den for z in residual]
                    order = sorted(range(4), key=lambda i: -(residual[i] % den))
                    for i in order[:4*center-sum(values)]:
                        values[i] += 1
                    assert sum(values) == center*4
                    for pos, value in zip(ids, values):
                        out[pos] = value
    return bytes(out), bytes(reuse), dict(reused=kept, shifted=moved, matched_tiles=matched,
                                          protected=sum(mask))


def check(exe, root):
    def invoke(cmd, fail=False, cwd=root):
        result = subprocess.run(cmd, cwd=cwd, capture_output=True, timeout=120)
        assert (result.returncode != 0) == fail, (cmd, result.stdout, result.stderr)
        return result.stdout

    rng = random.Random(3725)
    w, h = 13, 12
    key = bytes(rng.randrange(256) for _ in range(12*w*h))
    low = bytearray(v for y in range(h) for x in range(w)
                    for v in mean(key, w, min(2*w-2, 2*x+1), max(0, 2*y-1)))
    low[:6] = bytes([255, 0, 255, 0, 255, 0])
    low[3*(3*w+4)] ^= 128
    low[3*(5*w+5)] += 7
    write(root/"train.png", 2*w, 2*h, key)
    invoke([exe, "run", TOOLS/"vision_detail_train.nex", "0", str(2*w), str(2*h), "120"])
    model = json.loads((root/"detail.json").read_text())["q12"]
    write(root/"frame.png", w, h, low)
    mask = [int(i % w == 3) for i in range(w*h)]
    write(root/"protect.png", w, h, [255*m for m in mask for _ in range(3)])
    keep = bytes([0])*(w*h)
    files = ("detail.png", "reuse.png")
    cases = [(key, 3, 64, mask), (key, 3, 25, keep), (key, 0, 64, keep),
             (key, 4, 0, keep), (bytes([128])*len(key), 2, 64, keep)]
    for j, (ref, r, strength, protected) in enumerate(cases):
        if strength:
            write(root/"reference.png", 2*w, 2*h, ref)
        else:
            (root/"reference.png").unlink()
        want, evidence, stats = oracle(low, ref, protected, w, h, model, r, strength)
        if j == 0:
            assert stats["shifted"] > 60 and not evidence[3*(3*w+4)]
        if j in (3, 4):
            assert stats["reused"] == 0
        args = list(map(str, [w, h, r, strength, int(any(protected))]))
        pair = []
        for route in ("run", "interpret"):
            tool = [exe, route, TOOLS/"vision_reference.nex"]
            meta = json.loads(invoke(tool+["0", *args]))
            assert all(meta[k] == value for k, value in stats.items()), meta
            assert read(root/files[0], 2*w, 2*h) == want
            assert read(root/files[1], w, h) == evidence
            pair.append([(root/f).read_bytes() for f in files])
        assert pair[0] == pair[1]
    empty = root/"blank"
    empty.mkdir()
    for route in ("run", "interpret"):
        tool = [exe, route, TOOLS/"vision_reference.nex"]
        pre = json.loads(invoke(tool+["-1", "256", "256", "6", "64", "1"], cwd=empty))
        assert pre["max_probes"] == 2768896 and not list(empty.iterdir())
        for bad in ("0 257 1 1 64 0", "0 1 1 7 64 0", "0 1 1 0 65 0",
                    "0 1 1 0 0 2", "0 1 1 0 64 0"):
            invoke(tool+bad.split(), fail=True, cwd=empty)
            assert not list(empty.iterdir())
        write(root/"protect.png", w, h, bytes([127])*(3*w*h))
        invoke(tool+["0", str(w), str(h), "2", "64", "1"], fail=True)
        assert [(root/f).read_bytes() for f in files] == pair[0]
    print("PASS reference: 10 exact PNG pairs, integer oracle, 12 refusals, read-free preflight")

    source, guides, dest = root/"src", root/"guides", root/"out"
    source.mkdir()
    guides.mkdir()
    for i in range(5):
        write(source/f"frame_{i:03}.png", w, h, low)
    write(guides/"reference_001.png", 2*w, 2*h, key)
    write(guides/"protect_002.png", w, h, [255*m for m in mask for _ in range(3)])
    (guides/"cut_003").touch()
    write(guides/"reference_004.png", 2*w, 2*h, key)
    runner = [sys.executable, "-B", TOOLS/"vision_detail_sequence.py", "--nex", exe,
              "--model", root/"detail.json", "--source", source, "--guides", guides, "--radius", "3"]
    cmd = runner+["--out", dest]
    invoke(cmd+["--limit", "2"])
    first = (dest/"frame_001.png").stat().st_mtime_ns
    for name in ("cut_003", "reference_001.png", "protect_002.png"):
        p = guides/name
        original = p.read_bytes()
        p.write_bytes(original+b"!")
        invoke(cmd+["--resume"], fail=True)
        p.write_bytes(original)
    invoke(cmd+["--resume", "--strength", "63"], fail=True)
    assert not (dest/"frame_002.png").exists()
    resumed = invoke(cmd+["--resume"])
    assert json.loads(resumed.splitlines()[-1])["first"] == 2
    assert (dest/"frame_001.png").stat().st_mtime_ns == first
    frames = [read(dest/f"frame_{i:03}.png", 2*w, 2*h) for i in range(5)]
    assert frames[0] == frames[3] == render(low, w, h, model, 1)
    assert frames[1] == frames[4] == oracle(low, key, keep, w, h, model, 3, 64)[0] != frames[0]
    assert frames[2] == oracle(low, key, mask, w, h, model, 3, 64)[0]
    write(guides/"reference_004.png", 2*w, 2*h, bytes(len(key)))
    other = root/"other"
    invoke(runner+["--out", other])
    assert all(read(other/f"frame_{i:03}.png", 2*w, 2*h) == frames[i] for i in range(4))
    assert read(other/"frame_004.png", 2*w, 2*h) != frames[4]
    (guides/"cut_004").touch()
    invoke(runner+["--out", root/"bad"], fail=True)
    assert not (root/"bad").exists()
    print("PASS sequence: pause/resume, cut, new reference, protection, future independence, 5 refusals")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nex", type=Path)
    with TemporaryDirectory() as tmp:
        check(parser.parse_args().nex.resolve(strict=True), Path(tmp))
