"""Fixed crop motion, occlusions and a deliberate box-averaging ambiguity."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from film_test_io import read, write

ROOT = Path(__file__).resolve().parents[1]
W, H = 128, 96
ROW = W*3


def patch(n):
    # A four-pixel apron around the central crop supplies newly visible edges.
    return subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i",
        ROOT/"assets"/f"plate-{n:03}.png", "-vf", f"format=rgb24,crop={W+8}:{H+8}",
        "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], timeout=60)


def crop(buf, dx, dy):
    stride = 3*(W+8)
    start = (4+dy)*stride+3*(4+dx)
    return b"".join(buf[p:p+ROW] for p in range(start, start+H*stride, stride))


def reduce(rgb):
    return bytes((rgb[i]+rgb[i+3]+rgb[i+ROW]+rgb[i+ROW+3]+2)//4
                 for y in range(0, H, 2) for x in range(0, W, 2)
                 for i in range(y*ROW+x*3, y*ROW+x*3+3))


def mse(pred, target):
    assert len(pred) == len(target) == W*H*3
    return sum((x-y)**2 for x, y in zip(pred, target))/len(target)


def benchmark(exe, tmp):
    def nex(name, *args):
        result = subprocess.run([exe, "run", ROOT/"tools"/f"vision_{name}.nex", *map(str, args)],
                                cwd=tmp, capture_output=True, check=True, timeout=120)
        return result.stdout

    nex("detail_study", 0)
    data = {}
    for n in range(4, 13):
        buf = patch(n)
        ref = crop(buf, 0, 0)
        write(tmp/"reference.png", W, H, ref)
        # These are controlled translations of still crops, not natural video.
        shift = crop(buf, 3, -1)
        covered = bytearray(crop(buf, -1, 3))
        foreign = crop(patch(4 if n == 12 else n+1), 0, 0)
        mask = bytearray(W*H*3//4)
        for y in range(24, 72):
            start = y*ROW+48*3
            covered[start:start+96] = foreign[start:start+96]
            i = (y//2)*ROW//2+24*3
            mask[i:i+48] = bytes([255])*48
        write(tmp/"protect.png", W//2, H//2, mask)
        # Swap adjacent columns. The LR average is identical to the prior,
        # although the reference detail is now wrong at every changed pair.
        alias = bytes(ref[i+3 if (i//3)%2 == 0 else i-3] for i in range(len(ref)))
        assert reduce(alias) == reduce(ref)
        results = {}
        for case, target in (("pan", shift), ("occlusion", covered), ("ambiguous", alias)):
            low = reduce(target)
            write(tmp/"frame.png", W//2, H//2, low)
            row = {}
            for method, radius in (("spatial", None), ("static", 0), ("motion", 4), ("protected", 4)):
                if method == "protected" and case != "occlusion":
                    continue
                if radius is None:
                    nex("detail", 0, W//2, H//2, 1)
                    reused = 0
                else:
                    event = json.loads(nex("reference", 0, W//2, H//2, radius, 64, int(method == "protected")))
                    reused = event["reused"]
                pred = read(tmp/"detail.png", W, H)
                assert reduce(pred) == low
                if radius is None:
                    baseline = pred
                if method == "protected":
                    for y in range(24, 72):
                        i = y*ROW+48*3
                        assert pred[i:i+96] == baseline[i:i+96]
                row[method] = dict(mse=mse(pred, target), reused=reused)
            results[case] = row
        data[str(n)] = results
    means = {case: {m: sum(row[case][m]["mse"] for row in data.values())/len(data)
                    for m in methods} for case, methods in data["4"].items()}
    print(json.dumps(dict(plates=data, means=means,
                          model_sha256=sha256((tmp/"detail.json").read_bytes()).hexdigest(),
                          ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nex", type=Path)
    with TemporaryDirectory() as folder:
        benchmark(parser.parse_args().nex.resolve(strict=True), Path(folder))
