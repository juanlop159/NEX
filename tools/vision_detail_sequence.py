"""Stream a contiguous sequence through the hosted NEX 2x program, one frame at a time."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[1]
RENDER = ROOT / "tools/vision_detail.nex"
SOURCES = ("tools/vision_detail.nex", "lib/vision_detail.nex", "lib/film_rgb.nex", "lib/json.nex")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path, limit=16 << 20):
    require(not path.is_symlink() and path.is_file(), f"expected regular file: {path.name}")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    require(len(data) <= limit, f"oversize file: {path.name}")
    return data


def dims(data):
    require(data[:16] == b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" and data[24:26] == b"\x08\x02",
            "expected RGB8 PNG")
    return struct.unpack(">II", data[16:24])


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"))+"\n").encode()


def publish(path, data):
    # Link after the complete file is closed, never overwrite an existing entry.
    with TemporaryDirectory(dir=path.parent) as scratch:
        tmp = Path(scratch) / "pending"
        tmp.write_bytes(data)
        os.link(tmp, path)


def inputs(args):
    names = sorted(args.source.glob("frame_*.png"))
    require(1 <= len(names) <= 1000, "expected 1 to 1000 frames")
    hashes = []
    for i, path in enumerate(names):
        require(path.name == f"frame_{i:03}.png", "frames must be contiguous, starting at 000")
        data = read(path)
        if i == 0:
            w, h = dims(data)
            require(1 <= w <= 512 and 1 <= h <= 512, "dimensions outside 1..512")
        require(dims(data) == (w, h), f"shape mismatch: {path.name}")
        hashes.append(sha(data))
    model = read(args.model, 2048)
    job = dict(schema="nex-detail-sequence/1", width=w, height=h, adaptive=args.adaptive,
               frames=hashes, model=sha(model), binary=sha(read(args.nex, 64 << 20)),
               sources={name: sha(read(ROOT/name)) for name in SOURCES})
    return names, model, job


def execute(args):
    names, model, job = inputs(args)
    w, h = job["width"], job["height"]
    out = args.out
    require(not out.is_symlink() and not out.resolve().is_relative_to(args.source.resolve()),
            "use a separate output directory")
    if args.resume:
        require(out.is_dir() and (out/"job.json").is_file(), "no existing job to resume")
    else:
        out.mkdir(parents=True)
    require(not (out/".lock").is_symlink(), "unexpected lock symlink")
    with (out/".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = out/"job.json"
        if args.resume:
            require(read(manifest) == encode(job), "changed model, source, binary or frame sequence")
        else:
            publish(manifest, encode(job))
        identity = sha(encode(job))
        outputs = []
        allowed = {p.name for p in names} | {f"done_{i:03}.json" for i in range(len(names))}
        for pattern in ("frame_*.png", "done_*.json"):
            for path in out.glob(pattern):
                require(path.name in allowed and not path.is_symlink(), "unexpected sequence entry")
        # Verify the entire committed prefix before adding anything to the job.
        for i, path in enumerate(names):
            receipt = out/f"done_{i:03}.json"
            if receipt.exists():
                require(i == len(outputs), "gap in committed sequence")
                digest = sha(read(out/path.name))
                require(read(receipt) == encode([identity, i, digest]), "changed output or receipt")
                outputs.append(digest)
            elif (out/path.name).exists():
                require(i == len(outputs), "unexpected output after gap")
        start = len(outputs)
        end = min(len(names), start+args.limit)
        for i in range(start, end):
            t = time.monotonic()
            data = read(names[i])
            require(sha(data) == job["frames"][i], "source changed during render")
            with TemporaryDirectory(dir=out) as scratch:
                d = Path(scratch)
                (d/"frame.png").write_bytes(data)
                (d/"detail.json").write_bytes(model)
                cmd = [args.nex, "run", RENDER, "0", str(w), str(h), str(args.adaptive)]
                result = subprocess.run(cmd, cwd=d, check=True, stdout=subprocess.PIPE)
                require(json.loads(result.stdout) == dict(schema="nex-detail-render/1", mode=0,
                        adaptive=args.adaptive, width=2*w, height=2*h), "invalid render event")
                image = read(d/"detail.png")
                require(dims(image) == (2*w, 2*h), "wrong output shape")
            require(sha(read(args.nex, 64 << 20)) == job["binary"] and
                    all(sha(read(ROOT/name)) == digest for name, digest in job["sources"].items()),
                    "NEX executable or sources changed during render")
            dest = out/names[i].name
            if dest.exists():
                require(read(dest) == image, "uncommitted output differs from fresh render")
            else:
                publish(dest, image)
            outputs.append(sha(image))
            publish(out/f"done_{i:03}.json", encode([identity, i, outputs[-1]]))
            print(json.dumps(dict(frame=i, sha256=outputs[-1], seconds=time.monotonic()-t)), flush=True)
        require(inputs(args)[2] == job, "job changed during render")
        print(json.dumps(dict(event="complete" if end == len(names) else "paused",
                              identity=identity, first=start, end=end, frames=len(names))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("nex", "model", "source", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--adaptive", type=int, choices=(0, 1), default=1)
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    try:
        require(1 <= args.limit <= 1000, "limit outside 1..1000")
        args.nex = args.nex.resolve(strict=True)
        execute(args)
    except (ValueError, OSError, subprocess.CalledProcessError) as err:
        print(json.dumps(dict(event="error", detail=str(err))), file=sys.stderr)
        sys.exit(1)
