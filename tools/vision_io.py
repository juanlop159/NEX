"""Local files, reproducible inputs and bounded subprocesses for NEX Vision."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import sys
import tempfile
import time
import zlib

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "bin/nex-vision-darwin-arm64"
WEIGHTS = {
    "clip-sd15.safetensors": "d008943c017f0092921106440254dbbe00b6a285f7883ec8ba160c3faad88334",
    "sd15-unet.safetensors": "c83908253f9a64d08c25fc90874c9c8aef9a329ce1ca5fb909d73b0c83d1ea21",
    "taesd_decoder.safetensors": "f0fb51dd10d41c26612c070fa0b52ea0215a5ff90792134b4971109dd713c019",
}
TOKENIZER = {
    "vocab.json": "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
    "merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def check_image(data, job):
    """Check the host's non-interlaced RGB8 PNG, including the bounded raster."""
    w, h = job["width"], job["height"]
    require(0 < w <= 4000 and 0 < h <= 4000, "invalid PNG dimensions")
    require(data.startswith(b"\x89PNG\r\n\x1a\n"), "missing PNG header")
    offset = 8
    compressed = bytearray()
    after_data = False
    while True:
        require(offset + 12 <= len(data), "truncated PNG chunk")
        size, kind = struct.unpack_from(">I4s", data, offset)
        end = offset + 8 + size
        require(end + 4 <= len(data), "truncated PNG payload")
        crc, = struct.unpack_from(">I", data, end)
        require(zlib.crc32(data[offset+4:end]) == crc, "invalid PNG checksum")
        payload = data[offset+8:end]
        if offset == 8:
            require(kind == b"IHDR" and payload == struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0),
                    "invalid RGB PNG")
        elif kind == b"IDAT":
            require(not after_data, "non-contiguous PNG data")
            compressed.extend(payload)
        elif kind == b"IEND":
            require(not size and end + 4 == len(data) and compressed, "invalid PNG end or missing data")
            break
        else:
            require(kind.isalpha() and kind[0:1].islower(), "unexpected critical PNG chunk")
            after_data = bool(compressed)
        offset = end + 4
    stride = 1 + 3*w
    decoder = zlib.decompressobj()
    try:
        rows = decoder.decompress(compressed, stride*h + 1)
    except zlib.error as exc:
        raise ValueError("invalid compressed PNG data") from exc
    require(decoder.eof and not decoder.unused_data and len(rows) == stride*h,
            "invalid PNG raster length")
    require(all(f <= 4 for f in rows[::stride]), "invalid PNG filter")
    return sha(data)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, limit):
    require(path.is_file() and not path.is_symlink(), f"expected a regular file at {path.name}")
    with path.open("rb") as f:
        data = f.read(limit+1)
    require(len(data) <= limit, f"{path.name} exceeds byte budget")
    return data


def unique(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, "duplicate JSON field")
        obj[key] = value
    return obj


def parse(raw):
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    canonical(value)  # Reject non-finite values, including overflows.
    return value


def emit(event, **fields):
    print(canonical(dict(event=event, **fields)).decode("ascii"), flush=True)


def publish(path, data):
    """Commit exactly once, including when another entry is a dangling link."""
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(name, path)
        folder = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)
    finally:
        os.unlink(name)


def save(path, value):
    publish(path, canonical(value) + b"\n")


def unchanged(path, value):
    require(read(path, len(canonical(value))+1) == canonical(value)+b"\n",
            f"{path.name} differs from the recorded job")


@contextlib.contextmanager
def exclusive(root, resume):
    if not resume:
        root.mkdir(parents=True, exist_ok=False, mode=0o700)
    require(root.is_dir() and not root.is_symlink(), "invalid job directory")
    fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def sources(names):
    """Bind the entry points and all transitive NEX imports to the snapshot."""
    paths = [ROOT / name for name in names]
    manifest = {}
    while paths:
        path = paths.pop().resolve(strict=True)
        rel = path.relative_to(ROOT).as_posix()
        if rel in manifest:
            continue
        data = path.read_bytes()
        manifest[rel] = sha(data)
        if path.suffix == ".nex":
            for sub in re.findall(rb'(?m)^\s*use\s+"([^"]+)"\s*;', data):
                paths.append(path.parent / sub.decode("utf8"))
    return manifest


def identity(binary, entries):
    rev = None
    if (ROOT / ".git").exists():
        rev = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    manifest = sources(["tools/vision_io.py", *entries])
    return dict(commit=rev, sources=manifest, binary_sha256=digest(binary),
                system=platform.system(), arch=platform.machine(), os_version=platform.mac_ver()[0])


def verified(directory, expected):
    paths = {}
    for name, checksum in expected.items():
        path = (directory / name).resolve(strict=True)
        require(path.is_file() and digest(path) == checksum, f"wrong asset hash for {name}")
        paths[name] = path
    return paths


def stage(directory, assets, prefix=""):
    for name, path in assets.items():
        (directory / (prefix+name)).symlink_to(path)


def attempt(root):
    return Path(tempfile.mkdtemp(dir=root, prefix="attempt-"))


class Stream:
    """Read one bounded ASCII record at a time while preserving the raw stream."""
    def __init__(self, pipe, log):
        self.pipe, self.log = pipe, log
        self.remaining = 128*1024*1024

    def line(self, limit=128):
        row = self.pipe.readline(limit+1)
        self.log.write(row)
        self.remaining -= len(row)
        require(self.remaining >= 0 and len(row) <= limit and row.endswith(b"\n"),
                "missing or oversized NEX record, inspect the attempt log")
        return row[:-1].decode("ascii")

    def expect(self, tag):
        require(self.line() == tag, f"expected NEX marker {tag}")

    def finish(self):
        require(self.pipe.read(1) == b"", "trailing NEX output")


def execute(binary, tool, args, work, logs, label, consume):
    """Track real child CPU, peak RSS, status and wall time, including failures."""
    command = [binary, "run", ROOT / tool, *map(str, args)]
    start = time.monotonic()
    stdout, stderr = (logs / f"{label}.{s}.txt" for s in ("stdout", "stderr"))
    with stdout.open("xb") as out, stderr.open("xb") as err:
        proc = subprocess.Popen(command, cwd=work, env=dict(os.environ, NEX_NO_UPDATE="1"),
                                stdout=subprocess.PIPE, stderr=err)
        try:
            stream = Stream(proc.stdout, out)
            result = consume(stream)
            stream.finish()
        except BaseException:
            try:
                os.kill(proc.pid, 9)
            except ProcessLookupError:
                pass
            raise
        finally:
            proc.stdout.close()
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
            out.flush()
            err.flush()
            metrics = dict(seconds=time.monotonic()-start, exit_code=proc.returncode,
                           user_seconds=usage.ru_utime, system_seconds=usage.ru_stime,
                           peak_rss_bytes=usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
                           stdout_sha256=digest(stdout), stderr_sha256=digest(stderr))
            save(logs / f"{label}.metrics.json", metrics)
    require(proc.returncode == 0, f"{label} failed with exit {proc.returncode}")
    return result, metrics
