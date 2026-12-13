#!/usr/bin/env python3
"""Portable film contract checks. Add --plate PNG --out NEW for real NEX interruption and parity."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
from vision_film import CONTROLS, HOST, canonical, exclusive, frame, plan, sha

SPEC = ROOT/"examples/creator/vision-orbit.json"
PROGRAM = SPEC.with_suffix(".nex")


def portable():
    raw = SPEC.read_bytes()
    job, budget = plan(raw)
    assert budget["pcm_frames"]*job["fps"] == job["frames"]*48000
    assert budget["primary_rays"] == (job["width"]*job["height"]*job["frames"]
                                      *job["samples"]*job["shutter_samples"])
    invalid = [raw+b" "*4096, b'{"fps":24,'+raw[1:], b'[]', b'\xff', canonical(dict(job, extra=0))]
    for key in job:
        invalid.append(canonical({k: v for k, v in job.items() if k != key}))
    cases = dict(schema=["unknown"], frames=[1, 3601, 144.0], fps=[0, 23, 61], seed=[0, True],
                 width=[-1, 1921], height=[0, 1921], samples=[0, 65], bounces=[-1, 9],
                 shutter_samples=[0, 6, False, 1.0], controls=[{}, [], dict(job["controls"], extra=0)])
    for key, values in cases.items():
        invalid.extend(canonical({**job, key: value}) for value in values)
    for value in (False, [], "1", 1e7, None):
        invalid.append(canonical(dict(job, controls=dict(job["controls"], orbit=value))))
    for key, (lo, hi) in CONTROLS.items():
        for value in (lo-1, hi+1):
            invalid.append(canonical(dict(job, controls={**job["controls"], key: value})))
    for patch in (dict(width=1920, height=1920), dict(frames=61, fps=1),
                  dict(width=1280, height=720, samples=6, bounces=4)):
        invalid.append(canonical({**job, **patch}))
    for item in invalid:
        try:
            plan(item)
        except ValueError:
            continue
        raise AssertionError(item[:200])
    print(f"PASS film budget, timebase and {len(invalid)} invalid inputs")
    return job


def real(args, job):
    out = args.out
    out.mkdir(parents=True)
    spec, changed = out/"tiny.json", out/"changed.json"
    spec.write_bytes(canonical(dict(job, width=96, height=54, samples=1, bounces=1,
                                    shutter_samples=3, frames=5, fps=24)))
    changed.write_bytes(spec.read_bytes()+b"\n")
    partial, whole = out/"interrupted", out/"continuous"

    def command(folder, *flags, source=spec, plate=args.plate, program=PROGRAM):
        return [sys.executable, "-B", ROOT/"tools/vision_film.py", "render", source,
                "--plate", plate, "--program", program, "--nex", args.nex, "--out", folder, *flags]

    def run(label, code, *params, **kwargs):
        result = subprocess.run(command(*params, **kwargs), capture_output=True, timeout=180)
        (out/(label+".log")).write_bytes(result.stdout+result.stderr)
        assert not result.stderr and result.returncode == code, (label, result)
        final = json.loads(result.stdout.splitlines()[-1])
        assert code == 0 or final["event"] == "error", (label, final)
        return final

    def frozen(path):
        return sha(path.read_bytes()), path.stat().st_ino, path.stat().st_mtime_ns

    with (out/"interrupt.log").open("xb") as log:
        proc = subprocess.Popen(command(partial), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            for line in proc.stdout:
                log.write(line)
                if json.loads(line)["event"] == "frame":
                    proc.terminate()
                    break
            log.write(proc.communicate(timeout=60)[0])
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        assert proc.returncode == 130, proc.returncode
    first = partial/frame(0)
    before = frozen(first)
    assert not (partial/frame(1)).exists() and not (partial/"result.json").exists()
    for label, patch in (("job", dict(source=changed)), ("plate", dict(plate=first))):
        error = run("reject-"+label, 1, partial, "--resume", **patch)
        assert "input.json" in error["detail"]
    run("refuse-overwrite", 1, partial)
    with exclusive(partial, True):
        run("locked", 1, partial, "--resume")
    assert len(list(partial.glob("attempt-*"))) == 1
    assert run("pause", 0, partial, "--resume", "--max-frames", "1")["completed"] == 2
    resumed = run("resume", 0, partial, "--resume")
    assert resumed["first"] == 2 and resumed["event"] == "rendered"
    assert run("reopen", 0, partial, "--resume")["event"] == "verified_existing"
    clean = run("continuous", 0, whole)
    assert clean["first"] == 0 and clean["avi_sha256"] == resumed["avi_sha256"]
    assert frozen(first) == before
    result = json.loads((whole/"result.json").read_bytes())
    files = result["files"]
    assert set(files) == {"resonance.wav", "film.avi", *(frame(i) for i in range(5))}
    assert all(sha((whole/k).read_bytes()) == v for k, v in files.items())
    assert len({files[frame(i)] for i in range(5)}) == 5
    for original in whole.iterdir():
        if original.is_file():
            assert original.read_bytes() == (partial/original.name).read_bytes(), original.name
    print("PASS real SIGTERM after frame 0, identity, lock, pause, exact WAV, frames and AVI")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        temp = Path(tmp)
        for name in (frame(0), "frame_001.json", "resonance.wav", "film.avi", "result.json"):
            copy = shutil.copytree(whole, temp/name)
            path = copy/name
            data = bytearray(path.read_bytes())
            data[len(data)//2] ^= 1
            path.write_bytes(data)
            run("reject-"+name, 1, copy, "--resume")
        gap = shutil.copytree(whole, temp/"gap")
        (gap/"frame_002.json").unlink()
        run("gap", 1, gap, "--resume")
        # Simulate a crash between publishing the last PNG and linking its receipt.
        orphan = shutil.copytree(whole, temp/"orphan")
        for name in ("frame_004.json", "film.avi", "result.json"):
            (orphan/name).unlink()
        existing = frozen(orphan/frame(4))
        assert run("recover", 0, orphan, "--resume")["first"] == 4
        assert frozen(orphan/frame(4)) == existing
        assert (orphan/"result.json").read_bytes() == (whole/"result.json").read_bytes()
    print("PASS altered files and gaps rejected, verified orphan recovered")
    print(json.dumps(dict(avi_sha256=clean["avi_sha256"], first_sha256=before[0])))


def main():
    if not __debug__:
        raise SystemExit("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nex", type=Path, default=HOST)
    parser.add_argument("--plate", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if bool(args.plate) != bool(args.out):
        parser.error("use --plate and --out together")
    job = portable()
    if args.plate:
        real(args, job)


if __name__ == "__main__":
    main()
