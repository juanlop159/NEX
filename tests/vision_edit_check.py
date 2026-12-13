#!/usr/bin/env python3
"""Check a one-step masked fork of a completed Vision still, always on private copies."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, sort_keys=True, separators=(",", ":"))+"\n", encoding="ascii")


def mask(w, h, color, transparent=False):
    def chunk(name, payload):
        return struct.pack(">I", len(payload))+name+payload+struct.pack(">I", zlib.crc32(name+payload))

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    rows = (b"\0"+bytes(color)*w)*h
    extra = chunk(b"tRNS", bytes(6)) if transparent else b""
    return (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR", ihdr)+extra+
            chunk(b"IDAT", zlib.compress(rows))+chunk(b"IEND", b""))


def frozen(folder):
    return {p.name: (sha(p), p.stat().st_ino, p.stat().st_mtime_ns)
            for p in folder.iterdir() if p.is_file()}


def main():
    if not __debug__:
        raise SystemExit("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plan-only", action="store_true", help="run without a host or local weights")
    for flag in ("nex", "weights", "tokenizer"):
        p.add_argument("--"+flag, type=Path)
    a = p.parse_args()
    if not a.plan_only and not all((a.nex, a.weights, a.tokenizer)):
        p.error("provide --nex, --weights and --tokenizer or use --plan-only")
    out = a.out.resolve()
    if out.is_relative_to(a.parent.resolve(strict=True)):
        p.error("use a new output directory outside the original parent")
    out.mkdir(parents=True)
    parent, logs = out/"parent", out/"logs"
    parent.mkdir()
    logs.mkdir()
    names = ["input.json", "job.json", "vision.json", "tokens.json", "sd15.png", "result.json"]
    names.extend(path.name for path in a.parent.glob("step-*.json"))
    for name in names:
        source = a.parent/name
        assert source.is_file() and not source.is_symlink(), source
        shutil.copyfile(source, parent/name)
    initial = frozen(parent)
    job, result = load(parent/"job.json"), load(parent/"result.json")
    w, h, steps = job["width"], job["height"], job["steps"]
    k, branches = steps-1, 1 if job["guidance"] == 1 else 2
    reference = sha(parent/"sd15.png")
    assert reference == result["png_sha256"]
    last = f"step-{steps:03}.json"
    original = dict(schema="nex-vision-edit/1", parent_result_sha256=sha(parent/"result.json"),
                    fork_after=k, prompt=job["prompt"], negative=job["negative"])
    prompt = "A polished brass clock on a dark blue velvet table."
    if prompt == job["prompt"]:
        prompt = "A green lighthouse on the cliffs."
    changed = dict(original, prompt=prompt)
    same, different = out/"same.json", out/"different.json"
    write(same, original)
    write(different, changed)
    black, white = out/"black.png", out/"white.png"
    black.write_bytes(mask(w, h, (0, 0, 0)))
    white.write_bytes(mask(w, h, (255, 255, 255)))

    def run(label, edit, matte, *, src=parent, dest=None, resume=False, expect="plan"):
        mode = "plan" if dest is None else "render"
        cmd = [sys.executable, "-B", ROOT/"tools/vision_edit.py", mode, edit,
               "--parent", src, "--mask", matte]
        if dest is not None:
            cmd += ["--nex", a.nex, "--weights", a.weights, "--tokenizer", a.tokenizer, "--out", dest]
        if resume:
            cmd.append("--resume")
        log = logs/(label+".log")
        with log.open("xb") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=600)
        assert r.returncode == (1 if expect == "error" else 0), (log, r.returncode)
        events = [json.loads(line) for line in log.read_bytes().splitlines()]
        final = events[-1]
        assert final["event"] == expect, (label, final)
        if expect == "error":
            assert final["detail"] and not any(e["event"] == "step" for e in events), log
        return final

    cases = [("black", different, black), ("white", same, white), ("changed", different, white)]
    for label, edit, matte in cases:
        plan = run("plan-"+label, edit, matte)
        assert plan["parent_identity"] == result["identity"] and plan["audit"] is True
        assert plan["edit_sha256"] == sha(edit) and plan["mask_sha256"] == sha(matte)
        assert plan["fork_after"] == k and plan["remaining_steps"] == 1
        assert plan["budget"]["unet_calls"] == branches

    bad = out/"invalid.json"
    for i, fields in enumerate((dict(schema="other"), dict(parent_result_sha256="0"*64),
                                dict(fork_after=0), dict(fork_after=steps), dict(fork_after=True),
                                dict(fork_after=1.0), dict(prompt=" "), dict(negative=42),
                                dict(seed=1), dict(guidance=3), dict(width=w))):
        write(bad, dict(original, **fields))
        run(f"reject-spec-{i}", bad, white, expect="error")
    invalid = out/"invalid.png"
    for i, data in enumerate((mask(w+1, h, (0, 0, 0)), mask(w, h, (0, 1, 0)),
                              mask(w, h, (0, 0, 0), True), white.read_bytes()[:-1])):
        invalid.write_bytes(data)
        run(f"reject-mask-{i}", same, invalid, expect="error")

    # Mutate only a second copy. Even a well-formed alternative PNG must fail.
    altered = out/"altered"
    shutil.copytree(parent, altered)
    for name in names:
        path = altered/name
        if name == "sd15.png":
            path.write_bytes(white.read_bytes() if reference == sha(black) else black.read_bytes())
        elif name.startswith("step-"):
            state = load(path)
            state["data"]["latent"][0] += 1
            write(path, state)
        elif name == "tokens.json":
            ids = load(path)
            ids["positive"][1] = (ids["positive"][1]+1) % 49406
            write(path, ids)
        else:
            path.write_bytes(path.read_bytes()+b" ")
        run("reject-parent-"+name, same, white, src=altered, expect="error")
        shutil.copyfile(parent/name, path)
    assert frozen(parent) == initial
    print("PASS one-step plans and rejection of changed parent, parameters and masks", flush=True)
    if a.plan_only:
        return

    run("reject-nested", same, white, dest=parent/"nested", expect="error")
    assert not (parent/"nested").exists()
    for label, edit, matte in cases:
        child = out/label
        done = run(label, edit, matte, dest=child, expect="rendered")
        assert done["first"] == k and done["end"] == steps and done["unet_calls"] == branches
        assert list(child.glob("step-*.json")) == [child/last]
        assert (child/"edit.json").read_bytes() == edit.read_bytes()
        assert (child/"mask.png").read_bytes() == matte.read_bytes()
        assert (child/"vision.json").read_bytes() == (parent/"vision.json").read_bytes()
        base = load(child/"input.json")
        assert base["parent_result_sha256"] == original["parent_result_sha256"]
        assert base["parent_identity"] == result["identity"] and base["audit"] is True
        assert base["mask_sha256"] == sha(matte) and base["edit_sha256"] == sha(edit)
        actual = sha(child/"sd15.png")
        assert actual == done["png_sha256"] == load(child/"result.json")["png_sha256"]
        assert (actual == reference) == (label != "changed"), (label, reference, actual)
        assert (load(child/"tokens.json") == load(parent/"tokens.json")) == (label == "white")
        if label == "black":
            assert load(child/last)["data"]["latent"] == load(parent/last)["data"]["latent"]
        print("PASS", label, actual, flush=True)

    child = out/"black"
    snapshot = frozen(child)
    run("reject-existing", different, black, dest=child, expect="error")
    run("reject-new-mask", different, white, dest=child, resume=True, expect="error")
    run("reject-new-spec", same, black, dest=child, resume=True, expect="error")
    reopened = run("reopen", different, black, dest=child, resume=True, expect="verified_existing")
    assert reopened["png_sha256"] == reference and frozen(child) == snapshot

    # Simulate stops after the last COMMIT, before and after the attempt
    # receipt is durable. Only the second case has a complete audit trail.
    receipts = list(child.glob("attempt-*/attempt.json"))
    assert len(receipts) == 1
    for suffix in ("", "-audited"):
        recovery = out/("recovery"+suffix)
        recovery.mkdir()
        for name in snapshot.keys()-{"result.json", "sd15.png"}:
            shutil.copyfile(child/name, recovery/name)
        if suffix:
            logs = receipts[0].parent
            shutil.copytree(logs, recovery/logs.name)
        checkpoint = frozen(recovery)[last]
        resumed = run("resume"+suffix, different, black, dest=recovery, resume=True, expect="rendered")
        assert resumed["first"] == resumed["end"] == steps
        assert resumed["clip_calls"] == resumed["unet_calls"] == 0
        assert len(list(recovery.glob("attempt-*/attempt.json"))) == (2 if suffix else 1)
        assert frozen(recovery)[last] == checkpoint
        assert all(sha(recovery/name) == digest for name, (digest, _, _) in snapshot.items())
    gap = out/"gap"
    gap.mkdir()
    for name in snapshot.keys()-{last}:
        shutil.copyfile(child/name, gap/name)
    run("reject-gap", different, black, dest=gap, resume=True, expect="error")
    assert not (gap/last).exists() and frozen(parent) == initial
    print("PASS protected output, resume after final checkpoint, gap rejection and unchanged source")


if __name__ == "__main__":
    main()
