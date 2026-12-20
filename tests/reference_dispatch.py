"""Check exact VM parity and measure the same small two-step trajectory in both binaries."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

from sd_sampler_check import expected
from sd_unet_check import fixture


def measure(control, candidate, repeats):
    binaries = {"before": control, "after": candidate}

    def fingerprints():
        return {k: hashlib.sha256(path.read_bytes()).hexdigest() for k, path in binaries.items()}

    original = fingerprints()
    if original["before"] == original["after"]:
        raise SystemExit("supply distinct control and candidate binaries")
    print(json.dumps({"binaries": original}), flush=True)
    source = Path(__file__).with_name("sd_sampler.nex").resolve()
    inputs, weights = fixture()
    oracle = expected(weights, 1)
    reference = None
    stats = {}
    order = ("before", "after")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "sd-unet-fixture.safetensors").write_bytes(inputs)
        for engine in ("run", "interpret"):
            trials = {label: [] for label in order}
            for i in range(repeats):
                for label in order if i % 2 == 0 else order[::-1]:
                    binary = binaries[label]
                    start = time.perf_counter()
                    output = subprocess.check_output(
                        [binary, engine, source, "0"], cwd=tmp,
                        env=dict(os.environ, NEX_NO_UPDATE="1"), timeout=300)
                    trials[label].append(time.perf_counter() - start)
                    lines = output.splitlines()
                    assert len(lines) == len(oracle) + 1 == 140 and lines[-1] == b"PASS SD latent trajectory"
                    for j, (actual, want) in enumerate(zip(map(float, lines[:-1]), oracle)):
                        if j in (0, 1, 2, 3, 6, 7, 8):
                            assert actual == want
                        else:
                            assert math.isclose(actual, want, abs_tol=1e-8, rel_tol=1e-8)
                    if reference is None:
                        reference = output
                    assert reference == output, (engine, i, label)
            stats[engine] = dict(seconds=trials, median={k: statistics.median(v) for k, v in trials.items()})
            print(json.dumps({engine: stats[engine]}), flush=True)
    assert original == fingerprints(), "binary changed during measurement"
    print(json.dumps({"values": len(oracle), "sha256": hashlib.sha256(reference).hexdigest()}))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 20:
        parser.error("use 1 to 20 repeats per binary")
    measure(args.before.resolve(), args.after.resolve(), args.repeats)
