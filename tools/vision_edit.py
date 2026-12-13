#!/usr/bin/env python3
"""Fork the last DDIM steps of a verified Vision still into a separate masked edit."""
import argparse
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import tempfile
import zlib

import vision
from vision_io import (HOST, ROOT, TOKENIZER, WEIGHTS, attempt, canonical, check_image, emit,
                       exclusive, execute, identity, parse, publish, read, require, save, sha,
                       stage, unchanged, verified)

ENTRIES = ["tools/vision_edit.py", "tools/vision_edit.nex", "tools/vision.py",
           "tools/vision_plan.py", "tools/vision_tokens.nex"]
FIELDS = {"schema", "parent_result_sha256", "fork_after", "prompt", "negative"}
PNG_LIMIT = 2*1024*1024


def check_mask(data, job):
    digest = check_image(data, job)
    # check_image already bounded the decompressed RGB8 raster and checked CRCs.
    pos = 8
    packed = bytearray()
    while pos < len(data):
        size, kind = struct.unpack_from(">I4s", data, pos)
        require(kind != b"tRNS", "transparent mask")
        if kind == b"IDAT":
            packed.extend(data[pos+8:pos+8+size])
        pos += size+12
    rows = zlib.decompress(packed)
    stride = 1+3*job["width"]
    for pos in range(0, len(rows), stride):
        # Every PNG filter predicts from earlier samples of the same channel.
        # By induction equal RGB residuals are equivalent to equal RGB samples.
        line = rows[pos+1:pos+stride]
        require(line[::3] == line[1::3] == line[2::3], "mask must have R=G=B")
    return digest


def chain(folder, first, steps, key, count):
    """Verify a full trajectory or a child suffix, retaining its exact absolute indices."""
    latents = {}
    for i, path in enumerate(sorted(folder.glob("step-*.json")), first+1):
        require(i <= steps and path.name == f"step-{i:03}.json", "unexpected or missing step")
        data = read(path, 640*1024)
        latent = parse(data)["data"]["latent"]
        vision.validate(latent, count)
        expected = vision.record(key, i, latent)
        require(data == canonical(expected)+b"\n", f"invalid checkpoint {path.name}")
        latents[i] = latent
        key = expected["sha256"]
    return key, latents


def check_tokens(ids):
    require(type(ids) is dict and set(ids) == {"positive", "negative"}, "invalid parent tokens")
    for seq in ids.values():
        require(type(seq) is list and len(seq) == 77 and seq[0] == 49406 and 49407 in seq
                and all(type(n) is int and 0 <= n < 49408 for n in seq)
                and 49406 not in seq[1:] and all(n == 49407 for n in seq[seq.index(49407):]),
                "invalid parent token sequence")


def parent(folder, pinned, watched):
    # Bind the historical runtime through the pinned result. Never load code
    # or follow paths from that manifest. The edit records its own runtime.
    require(folder.is_dir() and not folder.is_symlink(), "invalid parent directory")
    files = ["job.json", "input.json", "vision.json", "tokens.json", "sd15.png", "result.json"]
    for path in [*(folder/name for name in files), *folder.glob("step-*.json")]:
        watched[path] = vision.stamp(path)
    result = read(folder/"result.json", 4096)
    require(pinned == sha(result), "wrong parent result SHA-256")
    raw = read(folder/"job.json", 4096)
    job, budget = vision.plan(raw)
    numeric = {k: job[k] for k in vision.NUMERIC}
    unchanged(folder/"vision.json", numeric)
    base = parse(read(folder/"input.json", 64*1024))
    runtime = base["runtime"]
    require(type(base["audit"]) is bool and type(runtime) is dict
            and set(runtime) == {"commit", "binary_sha256", "sources", "system", "arch", "os_version"}
            and type(runtime["sources"]) is dict
            and set(vision.ENTRIES + ["tools/vision_io.py"]) <= runtime["sources"].keys()
            and all(re.fullmatch("[0-9a-f]{64}", value)
                    for value in [runtime["binary_sha256"], *runtime["sources"].values()]),
            "invalid parent runtime")
    unchanged(folder/"input.json", dict(schema="nex-vision-input/1", job_sha256=sha(raw),
              audit=base["audit"], runtime=runtime, weights=WEIGHTS, tokenizer=TOKENIZER))
    ids = parse(read(folder/"tokens.json", 4096))
    check_tokens(ids)
    unchanged(folder/"tokens.json", ids)
    identifier = sha(canonical(dict(input=base, tokens=ids)))
    final, latents = chain(folder, 0, job["steps"], identifier, job["height"]*job["width"]//16)
    require(len(latents) == job["steps"], "parent trajectory incomplete")
    image = read(folder/"sd15.png", PNG_LIMIT)
    expected = vision.finish(folder, job, identifier, final, image)
    require(result == canonical(expected)+b"\n", "parent result differs from trajectory or image")
    return argparse.Namespace(job=job, numeric=numeric, budget=budget, ids=ids,
                              identity=identifier, latents=latents, image=image)


def prepare(args, watched):
    for path in (args.edit, args.mask):
        watched[path] = vision.stamp(path)
    raw = read(args.edit, 4096)
    edit = parse(raw)
    require(type(edit) is dict and set(edit) == FIELDS and edit["schema"] == "nex-vision-edit/1",
            "invalid edit schema or fields")
    require(vision.prompt(edit["prompt"]).strip(), "empty positive prompt")
    vision.prompt(edit["negative"])
    src = parent(args.parent, edit["parent_result_sha256"], watched)
    k = edit["fork_after"]
    require(type(k) is int and 1 <= k < src.job["steps"], "invalid fork_after")
    mask = read(args.mask, PNG_LIMIT)
    mask_hash = check_mask(mask, src.job)
    # Keep the original step count for NEX. Only the budget omits reused calls.
    budget = src.budget.copy()
    skipped = k*budget["clip_calls"]
    budget["unet_calls"] -= skipped
    budget["matrix_mac"] -= skipped*budget["per_unet"]["mac"]
    return argparse.Namespace(raw=raw, edit=edit, src=src, k=k, mask=mask, mask_hash=mask_hash,
                              budget=budget, job=dict(src.job, prompt=edit["prompt"], negative=edit["negative"]))


def stable(watched):
    for path, original in watched.items():
        require(vision.stamp(path) == original, f"{path.name} changed during edit")


def render(args, request, watched):
    src, job, k = request.src, request.job, request.k
    steps = job["steps"]
    root = args.out.absolute()
    require(not root.resolve().is_relative_to(args.parent.resolve()), "edit must be outside parent")
    binary = args.nex.resolve(strict=True)
    watched[binary] = vision.stamp(binary)
    inputs = vision.watched_assets(args.tokenizer, TOKENIZER, watched)
    weights = vision.watched_assets(args.weights, WEIGHTS, watched)
    base = dict(schema="nex-vision-edit-input/1", edit_sha256=sha(request.raw), audit=True,
                mask_sha256=request.mask_hash, parent_identity=src.identity, fork_after=k,
                parent_result_sha256=request.edit["parent_result_sha256"],
                runtime=identity(binary, ENTRIES), weights=WEIGHTS, tokenizer=TOKENIZER)
    for name in base["runtime"]["sources"]:
        watched[ROOT/name] = vision.stamp(ROOT/name)

    def guard():
        stable(watched)
        require(identity(binary, ENTRIES) == base["runtime"], "runtime changed during edit")

    def result(key, image):
        value = vision.finish(root, job, identifier, key, image)
        return dict(value, schema="nex-vision-edit-result/1", fork_after=k)

    guard()
    with exclusive(root, args.resume), tempfile.TemporaryDirectory(prefix="nex-edit-") as tmp:
        work = Path(tmp)
        if args.resume:
            unchanged(root/"input.json", base)
            unchanged(root/"vision.json", src.numeric)
            require(read(root/"edit.json", 4096) == request.raw, "edit bytes changed")
            require(read(root/"mask.png", PNG_LIMIT) == request.mask, "mask bytes changed")
        else:
            save(root/"input.json", base)
            save(root/"vision.json", src.numeric)
            publish(root/"edit.json", request.raw)
            publish(root/"mask.png", request.mask)
        logs = attempt(root)
        emit("start", directory=root.name, attempt=logs.name)
        (work/"parent").mkdir()
        (logs/"parent").mkdir()
        old_ids, _ = vision.tokenize(binary, src.job, inputs, work/"parent", logs/"parent")
        require(src.ids == old_ids, "parent tokens do not match its prompts")
        ids, token_metrics = vision.tokenize(binary, job, inputs, work, logs)
        guard()
        if args.resume and (root/"tokens.json").exists():
            unchanged(root/"tokens.json", ids)
        else:
            save(root/"tokens.json", ids)
        identifier = sha(canonical(dict(input=base, tokens=ids)))
        key, suffix = chain(root, k, steps, identifier, job["height"]*job["width"]//16)
        first = k+len(suffix)
        latent = suffix[first] if suffix else src.latents[k]
        if (root/"result.json").exists():
            require(first == steps, "edit result without all suffix steps")
            value = result(key, read(root/"sd15.png", PNG_LIMIT))
            unchanged(root/"result.json", value)
            emit("verified_existing", **value)
            return
        require(first == steps or not (root/"sd15.png").exists(), "premature image")
        end = min(steps, first+args.max_steps)
        emit("prefix", committed=first, target=end, fork_after=k, identity=identifier)
        stage(work, weights)
        save(work/"vision.json", src.numeric)
        save(work/"tokens.json", ids)
        save(work/"resume.json", latent)
        publish(work/"mask.png", request.mask)
        publish(work/"parent.png", src.image)
        for i in range(first+1, end+1):
            save(work/f"parent-{i:03}.json", src.latents[i])
        for folder in (work, root):
            for path in folder.iterdir():
                if path.is_file() and not path.is_symlink():
                    watched[path] = vision.stamp(path)
        guard()
        final, metrics = execute(
            binary, "tools/vision_edit.nex", [first, end, 1], work, logs, "render",
            lambda stream: vision.receive(stream, root, job, True, first, end, key,
                                          resume=latent, guard=guard))
        verified(args.tokenizer, TOKENIZER)
        verified(args.weights, WEIGHTS)
        guard()
        report = dict(attempt=logs.name, first=first, end=end, tokens=token_metrics,
                      render=metrics, unet_calls=(end-first)*request.budget["clip_calls"],
                      clip_calls=request.budget["clip_calls"] if end > first else 0)
        save(logs/"attempt.json", report)
        if end < steps:
            emit("paused", **report)
            return
        image = read(work/"sd15.png", PNG_LIMIT)
        value = result(final, image)
        if (root/"sd15.png").exists():
            require(read(root/"sd15.png", PNG_LIMIT) == image, "interrupted edit differs")
        else:
            publish(root/"sd15.png", image)
        save(root/"result.json", value)
        emit("rendered", **value, **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("plan", "render"):
        p = modes.add_parser(name)
        p.add_argument("edit", type=Path)
        for flag in ("parent", "mask"):
            p.add_argument("--"+flag, type=Path, required=True)
        if name == "render":
            for flag in ("weights", "tokenizer", "out"):
                p.add_argument("--"+flag, type=Path, required=True)
            p.add_argument("--nex", type=Path, default=HOST)
            p.add_argument("--resume", action="store_true")
            p.add_argument("--max-steps", type=int, choices=range(1, 33), default=32, metavar="N")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, vision.interrupted)
    try:
        watched = {}
        request = prepare(args, watched)
        stable(watched)
        if args.mode == "plan":
            emit("plan", edit_sha256=sha(request.raw), mask_sha256=request.mask_hash,
                 parent_identity=request.src.identity, fork_after=request.k, audit=True,
                 remaining_steps=request.job["steps"]-request.k, budget=request.budget,
                 token_count="unchecked", negative_used=request.job["guidance"] != 1)
        else:
            render(args, request, watched)
    except KeyboardInterrupt:
        emit("interrupted", recovery="resume with identical inputs")
        return 130
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError,
            subprocess.SubprocessError) as exc:
        emit("error", detail=str(exc))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
