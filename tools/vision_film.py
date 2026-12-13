#!/usr/bin/env python3
"""Plan or resume a local NEX film using a trusted repository program and PNG plate."""
import argparse
import math
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile
import time

from vision_io import (HOST, ROOT, attempt, canonical, emit, exclusive, execute, identity,
                       parse, publish, read, require, save, sha, unchanged)
from vision import check_image, interrupted

LIMITS = dict(width=(1, 1920), height=(1, 1920), frames=(2, 3600), fps=(1, 60),
              samples=(1, 64), bounces=(0, 8), seed=(1, 2147483646), shutter_samples=(1, 5))
CONTROLS = dict(orbit=(-1e6, 1e6), push=(-1e4, 4), horizon=(0, 1), sky_angle=(1, 180),
                exposure=(.001, 100), waves=(0, 1), aperture=(0, 10), light=(0, 80))
MIB = 1024**2


def plan(raw):
    require(len(raw) <= 4096, "job exceeds 4096 bytes")
    job = parse(raw)
    require(type(job) is dict and set(job) == {"schema", "controls", *LIMITS}
            and job["schema"] == "nex-vision-film/1", "invalid film schema or fields")
    for key, (lo, hi) in LIMITS.items():
        require(type(job[key]) is int and lo <= job[key] <= hi, f"invalid {key}")
    knobs = job["controls"]
    require(type(knobs) is dict and knobs.keys() == CONTROLS.keys(), "invalid controls")
    for key, value in knobs.items():
        lo, hi = CONTROLS[key]
        require(type(value) in (int, float) and lo <= value <= hi and math.isfinite(value),
                f"invalid control {key} (expected {lo} to {hi})")
    pixels = job["width"] * job["height"]
    rays = pixels * job["samples"]
    frames, fps = job["frames"], job["fps"]
    require(pixels <= 2*MIB and rays <= 16_000_000, "exceeds per-render ray or pixel budget")
    # This schema budgets the ORBIT scene (30 objects, 4 lights). The host
    # also checks the actual scene for each render before tracing any rays.
    require(rays*(job["bounces"]+1)*31*5 <= 4_000_000_000, "exceeds ORBIT scene work budget")
    require(48000 % fps == 0 and frames <= 60*fps, "invalid audio timebase or duration")
    return job, dict(frames=frames, fps=fps, width=job["width"], height=job["height"],
                     seconds=frames/fps, pcm_frames=frames*48000//fps,
                     primary_rays=rays*job["shutter_samples"]*frames, rgb_bytes=pixels*3*frames)


def frame(index):
    return f"frame_{index:03}.png"


def check_sound(data, count):
    fields = (b"RIFF", 36+4*count, b"WAVEfmt ", 16, 1, 2, 48000, 192000, 4, 16, b"data", 4*count)
    require(len(data) == 44+4*count and data[:44] == struct.pack("<4sI8sIHHIIHH4sI", *fields),
            "invalid stereo WAV or duration")
    return sha(data)


def commit(path, data, previous):
    # A crash between the two links leaves a single uncommitted payload. Only
    # adopt it after a fresh render of that item has reproduced every byte.
    if path.exists():
        require(read(path, len(data)) == data, f"interrupted {path.name} differs")
    else:
        publish(path, data)
    record = dict(name=path.name, sha256=sha(data), previous=previous)
    save(path.with_suffix(".json"), record)
    return sha(canonical(record))


def prefix(root, job, budget, key):
    names = ["resonance.wav", *(frame(i) for i in range(job["frames"]))]
    entries = {p.name for p in root.iterdir()
               if p.name.startswith(("frame_", "resonance.", "film.avi", "result."))}
    hashes = {}
    for name in names:
        path = root/name
        receipt = path.with_suffix(".json")
        entries.discard(name)
        if receipt.name not in entries:
            break
        entries.remove(receipt.name)
        data = read(path, 12*MIB)
        digest = (check_sound(data, budget["pcm_frames"]) if name == "resonance.wav"
                  else check_image(data, job))
        record = dict(name=name, sha256=digest, previous=key)
        unchanged(receipt, record)
        hashes[name] = digest
        key = sha(canonical(record))
    else:
        entries -= {"film.avi", "result.json"}
    require(not entries, "non-contiguous or unexpected film files")
    return hashes, key


def encode(binary, root, work, logs, job):
    target = work/"film.avi"
    command = [binary, "movie", root, str(job["fps"]), str(job["frames"]), target]
    start = time.monotonic()
    with (logs/"movie.stdout.txt").open("xb") as out, (logs/"movie.stderr.txt").open("xb") as err:
        proc = subprocess.Popen(command, cwd=work, stdout=out, stderr=err,
                                env=dict(os.environ, NEX_NO_UPDATE="1"))
        status = None
        try:
            while True:
                pid, code, usage = os.wait4(proc.pid, os.WNOHANG)
                if pid:
                    status = code
                    break
                if time.monotonic()-start >= 600:
                    raise subprocess.TimeoutExpired(command, 600)
                time.sleep(.02)
        finally:
            if status is None:
                proc.kill()
                _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
            save(logs/"movie.metrics.json", dict(seconds=time.monotonic()-start, exit_code=proc.returncode,
                 user_seconds=usage.ru_utime, system_seconds=usage.ru_stime,
                 peak_rss_bytes=usage.ru_maxrss*(1 if sys.platform == "darwin" else 1024)))
    require(proc.returncode == 0, "movie failed, inspect the attempt log")
    data = read(target, 129*MIB)
    require(len(data) >= 324 and data[:12] == struct.pack("<4sI4s", b"RIFF", len(data)-8, b"AVI ")
            and data[12:16] == b"LIST" and data[20:28] == b"hdrlavih"
            and struct.unpack_from("<I", data, 32)[0] == 1_000_000//job["fps"]
            and data[108:116] == b"vidsMJPG" and data[232:236] == b"auds"
            and data[-8-32*job["frames"]:][:4] == b"idx1"
            and struct.unpack_from("<I12xII", data, 48) == (job["frames"], job["width"], job["height"]),
            "invalid AVI")
    return data


def render(args, raw, job, budget):
    require(1 <= args.max_frames <= 3600, "invalid --max-frames")
    binary = args.nex.resolve(strict=True)
    program = args.program.resolve(strict=True).relative_to(ROOT)
    require(program.suffix == ".nex" and not args.program.is_symlink(), "invalid NEX program")
    plate = read(args.plate, 16*MIB)
    width, height = struct.unpack_from(">II", plate, 16)
    require(1 <= width <= 2048 and 1 <= height <= 2048, "invalid plate dimensions")
    check_image(plate, dict(width=width, height=height))
    entries = ["tools/vision_film.py", "tools/vision.py", "tools/vision_plan.py", program.as_posix()]
    host = identity(binary, entries)
    inputs = dict(program=program.as_posix(), host=host, job_sha256=sha(raw), plate_sha256=sha(plate))
    key = sha(canonical(inputs))
    root = args.out.absolute()
    with exclusive(root, args.resume):
        if args.resume:
            unchanged(root/"input.json", inputs)
        else:
            save(root/"input.json", inputs)
        hashes, last = prefix(root, job, budget, key)
        count = job["frames"]
        first = max(0, len(hashes)-1)
        end = min(count, first+args.max_frames)
        result = dict(schema="nex-vision-film-result/1", input_sha256=key, budget=budget, files=hashes)
        if (root/"result.json").exists():
            hashes["film.avi"] = sha(read(root/"film.avi", 129*MIB))
            unchanged(root/"result.json", result)
            emit("verified_existing", frames=count, avi_sha256=hashes["film.avi"])
            return
        logs = attempt(root)
        emit("start", first=first, end=end, attempt=logs.name, input_sha256=key)
        with tempfile.TemporaryDirectory(dir=logs) as tmp:
            work = Path(tmp)
            (work/"film.json").write_bytes(raw)
            (work/"plate.png").write_bytes(plate)
            if not hashes:
                execute(binary, program, [-1, 0], work, logs, "sound", lambda s: s.expect("SOUND"))
                audio = read(work/"resonance.wav", 12*MIB)
                hashes["resonance.wav"] = check_sound(audio, budget["pcm_frames"])
                require(host == identity(binary, entries), "NEX source or host changed")
                last = commit(root/"resonance.wav", audio, last)

            def receive(stream):
                nonlocal last
                for i in range(first, end):
                    stream.expect(f"FRAME {i}")
                    name = frame(i)
                    image = read(work/name, 8*MIB)
                    hashes[name] = check_image(image, job)
                    require(host == identity(binary, entries), "NEX source or host changed")
                    last = commit(root/name, image, last)
                    (work/name).unlink()
                    emit("frame", index=i, sha256=hashes[name])

            if first < end:
                execute(binary, program, [first, end], work, logs, "frames", receive)
            if end < count:
                emit("paused", completed=end, frames=count)
                return
            movie = encode(binary, root, work, logs, job)
            require(host == identity(binary, entries) and prefix(root, job, budget, key) == (hashes, last),
                    "source or committed footage changed")
            if (root/"film.avi").exists():
                require(read(root/"film.avi", 129*MIB) == movie, "interrupted AVI differs")
            else:
                publish(root/"film.avi", movie)
            hashes["film.avi"] = sha(movie)
            save(root/"result.json", result)
            emit("rendered", first=first, frames=count, attempt=logs.name, avi_sha256=hashes["film.avi"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("plan", "render"):
        p = modes.add_parser(name)
        p.add_argument("job", type=Path)
        if name == "render":
            for flag in ("plate", "program", "out"):
                p.add_argument("--"+flag, type=Path, required=True)
            p.add_argument("--nex", type=Path, default=HOST)
            p.add_argument("--resume", action="store_true")
            p.add_argument("--max-frames", type=int, default=3600, metavar="N")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    try:
        raw = read(args.job, 4096)
        job, budget = plan(raw)
        if args.mode == "plan":
            emit("plan", job_sha256=sha(raw), budget=budget)
        else:
            render(args, raw, job, budget)
    except KeyboardInterrupt:
        emit("interrupted", recovery="resume with identical inputs")
        return 130
    except (OSError, ValueError, TypeError, OverflowError, RecursionError, struct.error,
            subprocess.SubprocessError) as exc:
        emit("error", detail=str(exc))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
