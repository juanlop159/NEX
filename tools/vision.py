#!/usr/bin/env python3
"""Plan or render a local NEX Vision still on Apple Silicon. Python 3.11+."""
import argparse
import math
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

from vision_io import (HOST, ROOT, TOKENIZER, WEIGHTS, attempt, canonical, check_image, emit, exclusive,
                       execute, identity, parse, publish, read, require, save, sha, stage,
                       unchanged, verified)
from vision_plan import schedule

ENTRIES = ["tools/vision.py", "tools/vision_plan.py", "tools/vision_tokens.nex", "tools/vision_render.nex"]
KEYS = {"schema", "width", "height", "steps", "guidance", "seed", "prompt", "negative"}
NUMERIC = ("width", "height", "steps", "guidance", "seed")


def prompt(value):
    require(type(value) is str and value.isascii() and len(value) <= 256,
            "each prompt needs at most 256 ASCII bytes")
    require(all(c in "\t\n\r" or (" " <= c <= "~" and c not in "&<>") for c in value),
            "unsupported control, HTML or special-token syntax")
    return value.encode("ascii")


def plan(raw):
    require(len(raw) <= 4096, "job exceeds 4096 bytes")
    job = parse(raw)
    require(type(job) is dict and set(job) == KEYS and job["schema"] == "nex-vision/1",
            "expected exactly the nex-vision/1 fields")
    require(prompt(job["prompt"]).strip(), "empty positive prompt")
    prompt(job["negative"])
    require(type(job["seed"]) is int and 0 < job["seed"] < 2147483647, "invalid seed")
    budget = schedule(job["width"], job["height"], job["steps"], job["guidance"])
    return job, budget


def tokens(stream):
    ids = []
    for _ in range(154):
        s = stream.line(6)
        require(s.isdecimal() and int(s) < 49408, "invalid token ID")
        ids.append(int(s))
    result = dict(positive=ids[:77], negative=ids[77:])
    for seq in result.values():
        require(seq[0] == 49406 and 49406 not in seq[1:] and 49407 in seq, "missing token boundary")
        require(all(v == 49407 for v in seq[seq.index(49407):]), "invalid EOS padding")
    return result


def tokenize(binary, job, assets, work, logs):
    stage(work, assets, "clip-")
    for key in ("prompt", "negative"):
        (work / (key+".txt")).write_bytes(prompt(job[key]))
    return execute(binary, "tools/vision_tokens.nex", [], work, logs, "tokens", tokens)


def vector(stream, label, size):
    stream.expect(label)
    line = stream.line(32*size + 4)
    require(line.startswith("[") and line.endswith("]"), "expected numeric array")
    values = list(map(float, line[1:-1].split()))
    validate(values, size)
    return values


def validate(values, size):
    require(type(values) is list and len(values) == size, "invalid latent dimensions")
    require(all(type(x) is float and math.isfinite(x) and abs(x) <= 1e100 for x in values),
            "invalid latent value")


def record(previous, step, latent):
    data = dict(previous=previous, step=step, latent=latent)
    return dict(data=data, sha256=sha(canonical(data)))


def prefix(root, key, steps, count):
    """Validate the entire ordered prefix before any resumed denoising."""
    names = sorted(root.glob("step-*.json"))
    require(len(names) <= steps, "too many committed steps")
    latent = None
    for i, path in enumerate(names, 1):
        require(path.name == f"step-{i:03}.json", "non-contiguous steps")
        item = parse(read(path, 640*1024))
        latent = item["data"]["latent"]
        validate(latent, count)
        expected = record(key, i, latent)
        unchanged(path, expected)
        key = expected["sha256"]
    return len(names), key, latent


def stamp(path):
    """Detect replacement and in-place writes, even with a restored mtime."""
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def watched_assets(directory, expected, watched):
    # Start watching before hashing. Track the resolved files that stage() links.
    before = {name: stamp(directory / name) for name in expected}
    paths = verified(directory, expected)
    watched.update({path: before[name] for name, path in paths.items()})
    return paths


def receive(stream, root, job, audit, first, end, key, *, resume=None, guard=None):
    count = job["height"]*job["width"]//16
    dual = job["guidance"] != 1
    stream.expect("NEX-VISION/1")
    if audit:
        start = vector(stream, "START", count)
        if first:
            require(canonical(start) == canonical(resume), "START differs from committed latent")
        if first < end:
            vector(stream, "POS_CONTEXT", 77*768)
            if dual:
                vector(stream, "NEG_CONTEXT", 77*768)
    for i in range(first, end):
        stream.expect(f"STEP {i}")
        if audit:
            for role in (("NEG", "POS") if dual else ("POS",)):
                vector(stream, role+"_TRACE", 96)
                vector(stream, role+"_EPSILON", count)
            vector(stream, "EPSILON", count)
        z = vector(stream, "LATENT", count)
        stream.expect("COMMIT")
        checkpoint = record(key, i+1, z)
        if guard is not None:
            guard()
        save(root / f"step-{i+1:03}.json", checkpoint)
        key = checkpoint["sha256"]
        emit("step", completed=i+1, total=job["steps"], sha256=key)
    if end == job["steps"]:
        stream.expect("IMAGE")
    stream.expect("END NEX-VISION/1")
    return key


def finish(root, job, key, final_hash, image):
    result = dict(schema="nex-vision-result/1", status="rendered", identity=key,
                  final_step_sha256=final_hash, png_sha256=check_image(image, job),
                  dimensions=[job["width"], job["height"]], steps=job["steps"])
    return result


def render(a, raw, job, budget):
    root, binary = a.out.absolute(), a.nex.resolve(strict=True)
    watched = {binary: stamp(binary)}
    inputs = watched_assets(a.tokenizer, TOKENIZER, watched)
    weights = watched_assets(a.weights, WEIGHTS, watched)
    numeric = {k: job[k] for k in NUMERIC}
    base = dict(schema="nex-vision-input/1", job_sha256=sha(raw), audit=a.audit,
                runtime=identity(binary, ENTRIES), weights=WEIGHTS, tokenizer=TOKENIZER)
    for source in base["runtime"]["sources"]:
        watched[ROOT / source] = stamp(ROOT / source)

    def guard():
        # A SIGTERM can leave any published step as the next resume point.
        # Check the inputs before publication without rehashing GB of weights.
        for path, original in watched.items():
            require(stamp(path) == original, f"{path.name} changed during render")
        require(identity(binary, ENTRIES) == base["runtime"], "runtime changed during render")

    guard()
    with exclusive(root, a.resume), tempfile.TemporaryDirectory(prefix="nex-vision-") as tmp:
        work = Path(tmp)
        if a.resume:
            unchanged(root/"input.json", base)
            require(read(root/"job.json", 4096) == raw, "job bytes changed")
            unchanged(root/"vision.json", numeric)
        else:
            save(root/"input.json", base)
            publish(root/"job.json", raw)
            save(root/"vision.json", numeric)
        logs = attempt(root)
        emit("start", directory=root.name, attempt=logs.name)
        ids, token_metrics = tokenize(binary, job, inputs, work, logs)
        guard()
        if a.resume and (root/"tokens.json").exists():
            unchanged(root/"tokens.json", ids)
        else:
            save(root/"tokens.json", ids)
        identifier = sha(canonical(dict(input=base, tokens=ids)))
        steps = job["steps"]
        first, key, latent = prefix(root, identifier, steps, job["height"]*job["width"]//16)
        if (root/"result.json").exists():
            require(first == steps, "result without all steps")
            image = read(root/"sd15.png", 2*1024*1024)
            result = finish(root, job, identifier, key, image)
            unchanged(root/"result.json", result)
            emit("verified_existing", **result)
            return
        if first != steps:
            require(not (root/"sd15.png").exists(), "unexpected image before final step")
        end = min(steps, first + a.max_steps)
        emit("prefix", committed=first, target=end, identity=identifier)
        stage(work, weights)
        save(work/"vision.json", numeric)
        save(work/"tokens.json", ids)
        if latent is not None:
            save(work/"resume.json", latent)
        final_hash, metrics = execute(
            binary, "tools/vision_render.nex", [first, end, int(a.audit)], work, logs, "render",
            lambda stream: receive(stream, root, job, a.audit, first, end, key,
                                   resume=latent, guard=guard))
        verified(a.tokenizer, TOKENIZER)
        verified(a.weights, WEIGHTS)
        guard()
        report = dict(attempt=logs.name, first=first, end=end, tokens=token_metrics,
                      render=metrics, unet_calls=(end-first)*budget["clip_calls"],
                      clip_calls=budget["clip_calls"] if end > first else 0)
        save(logs/"attempt.json", report)
        if end < steps:
            emit("paused", **report)
            return
        image = read(work/"sd15.png", 2*1024*1024)
        result = finish(root, job, identifier, final_hash, image)
        if (root/"sd15.png").exists():
            require(read(root/"sd15.png", 2*1024*1024) == image, "interrupted image differs")
        else:
            publish(root/"sd15.png", image)
        save(root/"result.json", result)
        emit("rendered", **result, **report)


def interrupted(*_):
    raise KeyboardInterrupt()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("plan", "render"):
        p = modes.add_parser(name)
        p.add_argument("job", type=Path)
        if name == "render":
            for flag in ("weights", "tokenizer", "out"):
                p.add_argument("--"+flag, type=Path, required=True)
            p.add_argument("--nex", type=Path, default=HOST)
            p.add_argument("--audit", action="store_true")
            p.add_argument("--resume", action="store_true")
            p.add_argument("--max-steps", type=int, choices=range(1, 33), default=32, metavar="N")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    try:
        raw = read(args.job, 4096)
        job, budget = plan(raw)
        if args.mode == "plan":
            emit("plan", job_sha256=sha(raw), budget=budget, token_count="unchecked",
                 required_files=sorted([*WEIGHTS, *TOKENIZER]), negative_used=job["guidance"] != 1)
        else:
            render(args, raw, job, budget)
    except KeyboardInterrupt:
        emit("interrupted", recovery="resume with identical inputs")
        return 130
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError, subprocess.SubprocessError) as exc:
        emit("error", detail=str(exc))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
