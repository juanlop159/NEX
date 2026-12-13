"""Report (without quality thresholds) every fixed crop of the repository plates."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from film_test_io import read

ROOT = Path(__file__).resolve().parents[1]
W, H = 256, 160


def measure(target, low, rgb, exact):
    # Also constrain the baseline to each input mean. This isolates the
    # advantage of predicting contrast from the advantage of a known mean.
    error = corrected = 0
    for i, center in enumerate(low):
        y, x = divmod(i//3, W//2)
        at = 3*(2*y*W+2*x)+i%3
        ids = [at, at+3, at+3*W, at+3*W+3]
        truth = [target[j] for j in ids]
        a = [rgb[j] for j in ids]
        assert (sum(truth)+2)//4 == center
        if exact:
            assert sum(a) == 4*center
        error += sum((x-y)**2 for x, y in zip(a, truth))
        d = [4*x-sum(a) for x in a] if center not in (0, 255) else [0]*4
        q = max(4, (max(d)+254-center)//max(1, 255-center),
                (center-1-min(d))//max(1, center))
        b = [center+x//q for x in d]
        for j in sorted(range(4), key=lambda j: -(d[j] % q))[:4*center-sum(b)]:
            b[j] += 1
        assert sum(b) == 4*center and min(b) >= 0 and max(b) <= 255
        corrected += sum((x-y)**2 for x, y in zip(b, truth))
    return dict(mse=error/len(rgb), matched_mse=corrected/len(rgb))


def bench(exe, model, work, corner):
    def nex(suffix, *args):
        subprocess.run([exe, "run", ROOT/"tools"/f"vision_detail{suffix}.nex", *map(str, args)],
                       cwd=work, check=True, capture_output=True, timeout=180)

    def ffmpeg(source, op, dest):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", source, "-vf", op+",format=rgb24",
                        "-frames:v", "1", "-y", dest], cwd=work, check=True, timeout=60)

    results = {}
    checkpoint = work/"detail.json"
    if model:
        checkpoint.write_bytes(model.read_bytes())
    for index in range(4, 13):
        name = f"plate-{index:03}"
        crop = f"crop={W}:{H}" + (":128:96" if corner else "")
        ffmpeg(ROOT/"assets"/(name+".png"), crop, "target.png")
        if not model and index == 4:
            (work/"target.png").rename(work/"train.png")
            nex("_train", 0, W, H, 8192)
            continue
        nex("_pair", W, H)
        target = read(work/"target.png", W, H)
        low = read(work/"frame.png", W//2, H//2)
        row = {}
        for method in ("bicubic", "lanczos", "global", "adaptive"):
            learned = method in ("global", "adaptive")
            if learned:
                nex("", 0, W//2, H//2, int(method == "adaptive"))
            else:
                ffmpeg("frame.png", f"scale={W}:{H}:flags={method}", "detail.png")
            row[method] = measure(target, low, read(work/"detail.png", W, H), learned)
            (work/"detail.png").unlink()
        results[name] = row
    print(json.dumps(dict(training="external" if model else "plate-004", width=W, height=H,
                          region="128,96" if corner else "center",
                          sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                          ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                          plates=results), indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nex", type=Path)
    parser.add_argument("--model", type=Path, help="Frozen model trained without the nine plates")
    parser.add_argument("--corner", action="store_true", help="Use the disjoint crop at x=128, y=96")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        bench(args.nex.resolve(strict=True), args.model, Path(tmp), args.corner)
