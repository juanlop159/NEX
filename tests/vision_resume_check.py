#!/usr/bin/env python3
"""Real interruption, identity refusal, resume and comparison against a clean render."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if not __debug__:
        raise SystemExit("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("nex", "weights", "tokenizer", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True)
    job = ROOT/"examples/creator/vision-check.json"
    changed = a.out/"changed.json"
    data = json.loads(job.read_bytes())
    data["prompt"] += " "
    changed.write_text(json.dumps(data))
    partial, whole = a.out/"interrupted", a.out/"continuous"

    def command(spec, folder, *flags):
        return [sys.executable, ROOT/"tools/vision.py", "render", spec, "--nex", a.nex,
                "--tokenizer", a.tokenizer, "--weights", a.weights, "--out", folder, "--audit", *flags]

    def run(label, expected, *args):
        r = subprocess.run(command(*args), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
        (a.out/(label+".log")).write_bytes(r.stdout)
        assert r.returncode == expected, (label, r.returncode, r.stdout[-512:])
        return json.loads(r.stdout.splitlines()[-1])

    with (a.out/"interrupt.log").open("xb") as log:
        proc = subprocess.Popen(command(job, partial), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            for line in proc.stdout:
                log.write(line)
                if json.loads(line)["event"] == "step":
                    proc.terminate()
                    break
            log.write(proc.communicate(timeout=60)[0])
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        assert proc.returncode == 130, proc.returncode
    first = partial/"step-001.json"
    frozen = sha(first), first.stat().st_ino, first.stat().st_mtime_ns
    assert not (partial/"step-002.json").exists() and not (partial/"sd15.png").exists()
    error = run("reject", 1, changed, partial, "--resume")
    assert error["event"] == "error" and "input.json" in error["detail"]
    assert not (partial/"step-002.json").exists()
    resumed = run("resume", 0, job, partial, "--resume")
    assert resumed["first"] == 1 and resumed["unet_calls"] == 2
    reopened = run("reopen", 0, job, partial, "--resume")
    assert reopened["event"] == "verified_existing"
    straight = run("continuous", 0, job, whole)
    assert straight["first"] == 0 and straight["unet_calls"] == 4
    for name in ("step-001.json", "step-002.json", "sd15.png", "result.json"):
        assert (partial/name).read_bytes() == (whole/name).read_bytes(), name
    assert frozen == (sha(first), first.stat().st_ino, first.stat().st_mtime_ns)
    assert resumed["png_sha256"] == straight["png_sha256"] == sha(partial/"sd15.png")
    print("PASS real SIGTERM after step 1, changed prompt rejected, prefix intact, exact latent and PNG")
    print(json.dumps(dict(png_sha256=straight["png_sha256"], first_sha256=frozen[0],
                          identity=straight["identity"], continuous_attempt=straight["attempt"])))


if __name__ == "__main__":
    main()
