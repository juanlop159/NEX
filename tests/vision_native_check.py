"""Independent PNG storage and Vision oracle on a real IMAGE execution path."""
import argparse
import hashlib
import json
import random
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

from film_test_io import chunk, read, write
from vision_reference_check import mean, oracle
from vision_stability_check import expected

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
SIGNATURE = b"\x89PNG\r\n\x1a\n"


def container(w, h, data, color=2, split=False, before=b""):
    header = struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0)
    blocks = [data[:1], data[1:-3], data[-3:]] if split else [data]
    return (SIGNATURE + chunk(b"IHDR", header) + before +
            b"".join(chunk(b"IDAT", b) for b in blocks) + chunk(b"IEND", b""))


def filtered(rgb, stride, channels):
    scan = bytearray()
    for pos in range(0, len(rgb), stride):
        method = (pos // stride) % 5
        scan.append(method)
        for x in range(stride):
            i = pos + x
            a = rgb[i-channels] if x >= channels else 0
            b = rgb[i-stride] if pos else 0
            c = rgb[i-stride-channels] if pos and x >= channels else 0
            p = a+b-c
            best = min((a, b, c), key=lambda v: abs(v-p))
            scan.append((rgb[i] - (0, a, b, (a+b)//2, best)[method]) % 256)
    return scan


def png_cases(d, invoke, native):
    source = d / "input.png"
    dest = d / "round.png"
    tool = d / "round.nex"
    tool.write_text('fn main() { let a=image_read("input.png"); '
                    'png("round.png",a[0],a[1],a[2]); }')
    w, h = 97, 76
    kinds = set()
    for n, level, strategy in [(3, 0, 0), (3, 6, zlib.Z_FIXED), (3, 9, 0), (4, 6, 0)]:
        px = bytes((i*3+i//(n*w)*11+i//7) % 256 for i in range(w*h*n))
        raw = filtered(px, n*w, n)
        enc = zlib.compressobj(level, strategy=strategy)
        data = enc.compress(raw) + enc.flush()
        kinds.add((data[2] >> 1) & 3)
        source.write_bytes(container(w, h, data, 2 if n == 3 else 6, True, chunk(b"tEXt", b"note\0ok")))
        invoke(tool)
        target = px if n == 3 else bytes(
            (v*257*px[i+3]//255+128)//257 for i in range(0,len(px),4) for v in px[i:i+3])
        assert read(dest, w, h) == target, (n, level, strategy)
        # Read the VM's own output (stored blocks) and the host's compressed output.
        dest.replace(source)
        invoke(tool)
        assert read(dest, w, h) == target
        dest.unlink()
    assert kinds == {0, 1, 2}, kinds
    data = zlib.compress(b"\0\x80\x06\xff")
    valid = container(1, 1, data)
    corrupt = bytearray(valid)
    corrupt[-13] ^= 1  # IDAT CRC
    bad = [valid[:20], corrupt, container(1, 1, data[:-1]+bytes([data[-1]^1])),
           container(1, 1, zlib.compress(b"\x05abc")), container(1, 1, data[:3]),
           container(2, 1, data), container(1, 1, b'\x78\x01\x07\x00\x00\x00\x00\x00')]
    if native:
        bad += [valid+b'x', container(1, 1, data+data),
                container(1, 1, data, before=chunk(b"tRNS", bytes(6))),
                container(1025, 1, zlib.compress(bytes(3076))),
                container(1, 1, zlib.compress(bytes(4096))),
                container(1, 1, data, before=chunk(b"ABCD", b''))]
    for image in bad:
        source.write_bytes(image)
        invoke(tool, fail=True)
        assert not dest.exists()
    return len(bad)


def guided(d, invoke):
    w, h = 13, 10
    rng = random.Random(327)
    key = bytes(rng.randrange(16, 239) for _ in range(12*w*h))
    write(d/"train.png", 2*w, 2*h, key)
    invoke(TOOLS/"vision_detail_train.nex", 0, 2*w, 2*h, 100)
    model = json.loads((d/"detail.json").read_bytes())["q12"]
    write(d/"reference.png", 2*w, 2*h, key)
    previous = None
    for t in range(2):
        low = bytes(v+2*t for y in range(h) for x in range(w)
                    for v in mean(key, w, min(2*w-2, 2*x+1), 2*y))
        mask = [int(i == 20+t) for i in range(w*h)]
        write(d/"frame.png", w, h, low)
        write(d/"protect.png", w, h, bytes(v*255 for v in mask for _ in range(3)))
        want, reuse, stats = oracle(low, key, mask, w, h, model, 3, 32)
        meta = json.loads(invoke(TOOLS/"vision_reference.nex", 0, w, h, 3, 32, 1))
        assert stats["shifted"] > 0 and all(meta[k]==v for k,v in stats.items())
        assert read(d/"detail.png", 2*w, 2*h) == want
        assert read(d/"reuse.png", w, h) == reuse
        if previous is None:
            (d/"detail.png").replace(d/"previous.png")
            (d/"protect.png").replace(d/"previous-mask.png")
            previous = want
        else:
            target, count = expected(want, previous, w, h, 32, {20,21})
            meta = json.loads(invoke(TOOLS/"vision_stability.nex", 0, w, h, 32, 1, 1))
            assert meta["stabilized"] == count > 0
            assert read(d/"stable.png", 2*w, 2*h) == target
            return hashlib.sha256(target).hexdigest()


def native_sequence(d, command):
    # Standalone ARM64 launcher. A cross-platform emulator prefix belongs to
    # the surrounding VM harness, not to a sequence's binary identity.
    vm, _, core = command
    local = d / "core.json"
    local.write_bytes(Path(core).read_bytes())
    src, key, dst = (d / name for name in ("source", "guides", "out"))
    src.mkdir()
    key.mkdir()
    (key/"reference_000.png").write_bytes((d/"reference.png").read_bytes())
    (key/"cut_002").touch()
    for i in range(3):
        (src/f"frame_{i:03}.png").write_bytes((d/"frame.png").read_bytes())
    cmd = [sys.executable, "-B", TOOLS/"vision_detail_sequence.py", "--nex", vm,
           "--native-core", local, "--model", d/"detail.json", "--guides", key,
           "--source", src, "--out", dst, "--stability", "32", "--strength", "32"]

    def start(*extra, refuse=False):
        p = subprocess.run([*cmd, *extra], capture_output=True, timeout=180)
        assert p.returncode == int(refuse), (p.stdout, p.stderr)
        if refuse:
            assert b"changed model" in p.stderr, p.stderr
        else:
            return [json.loads(line) for line in p.stdout.splitlines()]

    assert start("--limit", "1")[-1]["event"] == "paused"
    assert json.loads((dst/"job.json").read_bytes())["native_core"] == hashlib.sha256(
        local.read_bytes()).hexdigest()
    first = dst/"frame_000.png"
    before = first.stat().st_mtime_ns, first.read_bytes()
    local.write_bytes(local.read_bytes()+b"\n")
    start("--resume", refuse=True)
    assert not (dst/"frame_001.png").exists()
    local.write_bytes(Path(core).read_bytes())
    resumed = start("--resume")
    assert resumed[-1]["first"] == 1 and resumed[-1]["event"] == "complete"
    assert resumed[0]["stabilized"] > 0 and "reference" not in resumed[1]
    assert (first.stat().st_mtime_ns, first.read_bytes()) == before
    # After a cut, the third result must equal independent spatial inference.
    from vision_detail_check import render
    model = json.loads((d/"detail.json").read_bytes())["q12"]
    low = read(d/"frame.png", 13, 10)
    assert read(dst/"frame_002.png", 26, 20) == render(low, 13, 10, model, 1)
    print("PASS native sequence: changed core refused, resumed prefix preserved, cut resets")


def main(command):
    if not __debug__:
        raise SystemExit("assertions required")
    with TemporaryDirectory() as tmp:
        d = Path(tmp)

        def invoke(program, *args, fail=False):
            p = subprocess.run([*command, program, *map(str, args)], cwd=d, timeout=180,
                               capture_output=True)
            assert p.returncode == int(fail), (program, args, p.returncode, p.stderr)
            if fail:
                assert b"image_read" in p.stderr, p.stderr
            return p.stdout

        rejected = png_cases(d, invoke, command[-2] == "run")
        digest = guided(d, invoke)
        if len(command) == 3 and command[1] == "run":
            native_sequence(d, command)
    print(f"PASS Vision PNG: 3 DEFLATE modes, 5 filters, RGB/RGBA, {rejected} refusals, "
          f"motion, masks and stabilization, RGB {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("executable", type=Path)
    parser.add_argument("--native-core", type=Path)
    args = parser.parse_args()
    exe = str(args.executable.resolve(strict=True))
    if args.native_core:
        main([exe, "run", str(args.native_core.resolve(strict=True))])
    else:
        for route in ("run", "interpret"):
            main([exe, route])
