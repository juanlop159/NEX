"""Score five 2x policies against a supplied earlier key and subsequent RGB8 frames."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from film_test_io import read

TOOLS = Path(__file__).resolve().parents[1]/"tools"


def score(args):
    from vision_detail_sequence import dims
    source, work = args.source.resolve(), args.out.resolve()
    assert args.start >= 0 and 2 <= args.count <= 100 and not work.is_relative_to(source)
    exe = args.nex.resolve(strict=True)
    work.mkdir(parents=True)
    for name in ("prior", "low", "ref"):
        (work/name).mkdir()
    hashes = []
    for i in range(args.count+1):
        data = (source/f"frame_{args.start+i:03}.png").read_bytes()
        if not i:
            w, h = dims(data)
            assert 2 <= w <= 512 and 2 <= h <= 512 and not (w%2 or h%2)
            (work/"prior/reference_000.png").write_bytes(data)
        assert dims(data) == (w, h)
        hashes.append(sha256(data).hexdigest())
        (work/f"ref/frame_{i:03}.png").write_bytes(data)
        if i:
            p = work/f"pair{i}"
            p.mkdir()
            (p/"target.png").write_bytes(data)
            subprocess.run([exe, "run", TOOLS/"vision_detail_pair.nex", str(w), str(h)],
                           cwd=p, check=True, capture_output=True, timeout=120)
            (p/"frame.png").rename(work/f"low/frame_{i-1:03}.png")
    model = work/"detail.json"
    subprocess.run([exe, "run", TOOLS/"vision_detail_study.nex", "0"], cwd=work,
                   check=True, capture_output=True, timeout=120)
    report = dict(sha256=hashes, model=sha256(model.read_bytes()).hexdigest(),
                  target_width=w, target_height=h, start=args.start, count=args.count, methods={})
    guided = ["--guides", work/"prior"]
    for method, extra in (("spatial", []), ("static", guided+["--radius", "0"]),
                          ("full", guided), ("half", guided+["--strength", "32"]),
                          ("stable", guided+["--strength", "32", "--stability", "32"])):
        dest = work/method
        cmd = [sys.executable, "-B", TOOLS/"vision_detail_sequence.py", "--source", work/"low",
               "--nex", exe, "--model", model, "--out", dest, *extra]
        with (work/(method+".jsonl")).open("xb") as log:
            subprocess.run(cmd, check=True, stdout=log, timeout=120*args.count)
        # Decode independently. Compare changes from frame 1 to 2 onward,
        # excluding the earlier reference from both error measures.
        previous = None
        errors, temporal = [], []
        for i in range(args.count):
            name = f"frame_{i:03}.png"
            pred = read(dest/name, w, h)
            low = read(work/"low"/name, w//2, h//2)
            target = read(work/f"ref/frame_{i+1:03}.png", w, h)
            for j, value in enumerate(low):
                y, x = divmod(j//3, w//2)
                a = 6*(y*w+x)+j%3
                assert sum(pred[a+offset] for offset in (0, 3, 3*w, 3*w+3)) == 4*value
            err = [x-y for x, y in zip(pred, target)]
            errors.append(sum(x*x for x in err)/len(err))
            if previous is not None:
                temporal.append(sum((x-y)**2 for x, y in zip(err, previous))/len(err))
            previous = err
        report["methods"][method] = dict(mse=sum(errors)/len(errors), delta=sum(temporal)/len(temporal),
                                         frames=errors, differences=temporal)
    data = json.dumps(report, indent=2, allow_nan=False)
    (work/"measurements.json").write_text(data)
    print(data)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nex", type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=9)
    sys.path.insert(0, str(TOOLS))
    score(parser.parse_args())
