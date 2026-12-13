"""Compare tiled NEX output to a direct, unbounded, whole-shot RGB oracle."""
import argparse
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from film_test_io import read, write
from st_oracle import predict

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def reference(shape, rgb, weights, blend, cut):
    t, h, w = shape
    result = bytearray()
    for start, end in ([(0, cut), (cut, t)] if cut else [(0, t)]):
        shot = rgb[start*h*w*3:end*h*w*3]
        out = bytearray(len(shot))
        for c in range(3):
            x = [v/255 for v in shot[c::3]]
            y = predict((end-start, h, w), x, weights)
            out[c::3] = bytes(math.floor(255*max(0, min(1, a+blend*(b-a)/1000))+.5)
                              for a, b in zip(x, y))
        result.extend(out)
    return bytes(result)


def check(exe, d):
    def call(route, name, *args, fail=False):
        p = subprocess.run([exe, route, TOOLS/name, *map(str, args)], cwd=d,
                           capture_output=True, text=True, timeout=180)
        assert (p.returncode != 0) == fail, (route, args, p.stdout, p.stderr)
        return p.stdout

    def job(*args, route="run", fail=False):
        raw = call(route, "vision_temporal_tiles.nex", *args, fail=fail)
        if fail or args[0] == -1:
            assert not list(d.glob("frame_*.png"))
        if not fail:
            body = json.loads(raw)
            assert body["schema"] == "nex-vision-temporal-tiles/1"
            assert body["pixels"] == math.prod(args[1:4]) and body["cut"] == args[5]
            return body

    # Dimension-only preflight, with no checkpoint and no frames.
    job(-1, 4, 128, 128, 1000, 3, 1)
    # No model file for the independent same-pixel temporal baseline.
    for i in range(4):
        write(d/f"noisy_{i:03}.png", 2, 2, [10*i*i+1]*12)
    for route in ("run", "interpret"):
        call(route, "vision_temporal_mean.nex", -1, 4, 2, 2, 1)
        assert not list(d.glob("frame_*.png"))
        call(route, "vision_temporal_mean.nex", 0, 4, 2, 2, 1)
        for i, value in enumerate((1, 26, 48, 66)):
            path = d/f"frame_{i:03}.png"
            assert read(path, 2, 2) == bytes([value]*12)
            path.unlink()
    defaults = [-1, 4, 128, 128, 1000, 3, 1]
    bad = [(0, 1), (1, 0), (1, 11), (1, 5), (2, 1), (3, 129), (2, 2.5),
           (4, -1), (4, 1001), (5, -1), (5, 4), (5, 1.5), (6, 2)]
    for i, value in bad:
        args = defaults.copy()
        args[i] = value
        job(*args, fail=True)
    call("run", "creator_st_train.nex", 0, 17, 256)
    checkpoint = (d/"st-weights.json").read_bytes()
    a, b = json.loads(checkpoint)["weights"]

    def inputs(shape, rgb, prefix="noisy"):
        t, h, w = shape
        n = h*w*3
        assert len(rgb) == t*n
        for i in range(t):
            write(d/f"{prefix}_{i:03}.png", w, h, rgb[i*n:(i+1)*n])

    def run(shape, rgb, *, blend=1000, cut=0, mask=None, route="run"):
        inputs(shape, rgb)
        if mask is not None:
            inputs(shape, bytes(255*v for v in mask for _ in range(3)), "repair")
        report = job(0, *shape, blend, cut, int(mask is not None), route=route)
        t, h, w = shape
        paths = [d/f"frame_{i:03}.png" for i in range(t)]
        encoded = [p.read_bytes() for p in paths]
        got = b"".join(read(p, w, h) for p in paths)
        want = reference(shape, rgb, a+b, blend, cut)
        if mask is not None:
            want = bytes(v if mask[i//3] else rgb[i] for i, v in enumerate(want))
        assert got == want, (shape, blend, cut, route)
        assert report["selected_pixels"] == (sum(mask) if mask is not None else t*h*w)
        for p in paths:
            p.unlink()
        return encoded, report

    def pattern(shape):
        return bytes((i*37+i//17+11*(i%7)) % 256 for i in range(3*math.prod(shape)))

    # Exercise the full 8x11x11 receptive block and final partial tiles.
    large = (10, 16, 17)
    raw = pattern(large)
    _, dense = run(large, raw)
    assert dense["tiles"] == dense["active_tiles"] == 27
    mask = [int(i == (5*16+7)*17+7) for i in range(math.prod(large))]
    _, sparse = run(large, raw, mask=mask)
    assert sparse["active_tiles"] == 1 and sparse["evaluated_pixels_including_halos"] == 968
    _, empty = run(large, raw, mask=[0]*len(mask))
    assert empty["active_tiles"] == empty["evaluated_pixels_including_halos"] == 0

    small = (5, 8, 9)
    rgb = pattern(small)
    direct = run(small, rgb, blend=625)
    assert direct == run(small, rgb, blend=625, route="interpret")
    # Cut inside the first time tile. Changing the next shot must leave
    # the previous one exact. The uncut control must detect the change.
    split = run(small, rgb, cut=3)
    assert split == run(small, rgb, cut=3, route="interpret")
    changed = rgb[:3*8*9*3] + bytes(2*8*9*3)
    assert split[0][:3] == run(small, changed, cut=3)[0][:3]
    assert direct[0][:3] != run(small, changed, blend=625)[0][:3]
    assert run(small, rgb, blend=0, cut=1)[1]["active_tiles"] == 0
    run((2, 2, 2), pattern((2, 2, 2)), cut=1)
    inputs(small, rgb)
    inputs(small, bytes(len(rgb)), "repair")
    write(d/"repair_004.png", 9, 8, bytes([127]*9*8*3))
    job(0, *small, 1000, 0, 1, fail=True)
    write(d/"noisy_004.png", 8, 8, bytes(8*8*3))
    job(0, *small, 1000, 0, 0, fail=True)
    assert (d/"st-weights.json").read_bytes() == checkpoint
    print(f"PASS whole-shot RGB, 10 exact route PNGs, hard cut, 1/27 active tiles, {len(bad)+2} refusals")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nex", type=Path)
    with TemporaryDirectory() as tmp:
        check(parser.parse_args().nex.resolve(strict=True), Path(tmp))
