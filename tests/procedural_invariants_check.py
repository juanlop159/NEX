"""Compare exact pre-optimization scene bytes on the same NEX runtime.

No timing threshold, tolerance, golden regeneration or model download.
Run from a checkout with the pinned baseline commit available.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = "6ae54ec29f7ce7f16362c26c62208f9702ae0231"
SCENES = (
    ("examples/aurora.nex", "aurora.png", ((64, 40), (97, 61))),
    ("examples/creator/rain-study.nex", "rain-study.png", ((64, 64), (97, 67))),
)

def render(exe, route, source, name, dimensions):
    with tempfile.TemporaryDirectory(prefix="nex-scene-") as tmp:
        start = time.monotonic()
        result = subprocess.run(
            [str(exe), route, str(source), *map(str, dimensions)],
            cwd=tmp, env=dict(os.environ, NEX_NO_UPDATE="1"),
            capture_output=True, timeout=180, check=False)
        elapsed = time.monotonic() - start
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace")[-2000:])
        raw = (Path(tmp) / name).read_bytes()
        if raw[:8] != b"\x89PNG\r\n\x1a\n" or raw[12:16] != b"IHDR":
            raise ValueError("invalid PNG signature or header")
        if (int.from_bytes(raw[16:20], "big"),
                int.from_bytes(raw[20:24], "big")) != dimensions:
            raise ValueError("wrong PNG dimensions")
        return raw, elapsed

def compare(exe, route):
    with tempfile.TemporaryDirectory(prefix="nex-baseline-") as tmp:
        for path, name, sizes in SCENES:
            baseline = Path(tmp) / Path(path).name
            baseline.write_bytes(subprocess.check_output(
                ["git", "-C", str(ROOT), "show", f"{BASE}:{path}"]))
            current = ROOT / path
            for index, dimensions in enumerate(sizes):
                sources = [("baseline", baseline), ("candidate", current)]
                if index % 2:
                    sources.reverse()
                results = {label: render(exe, route, source, name, dimensions)
                           for label, source in sources}
                old, old_seconds = results["baseline"]
                new, new_seconds = results["candidate"]
                same = old == new
                report = dict(scene=path, route=route, dimensions=dimensions,
                              baseline_revision=BASE, byte_identical=same,
                              baseline_sha256=hashlib.sha256(old).hexdigest(),
                              candidate_sha256=hashlib.sha256(new).hexdigest(),
                              baseline_seconds=old_seconds,
                              candidate_seconds=new_seconds)
                print(json.dumps(report, sort_keys=True), flush=True)
                if not same:
                    raise AssertionError("candidate changed PNG bytes")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nex", type=Path)
    parser.add_argument("route", choices=("run", "interpret"))
    args = parser.parse_args()
    compare(args.nex.resolve(strict=True), args.route)

if __name__ == "__main__":
    main()
