"""Small offline acceptance test for Tideglass. No external media or weights."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import wave
from film_test_io import read

ROOT = Path(__file__).resolve().parents[1]


def test(engine, folder):
    out = folder / "clip"
    cmd = [sys.executable, "-B", ROOT/"tools/tideglass.py", "--out", out, "--width", "96", *engine]

    def invoke(*options, fail=False):
        p = subprocess.run([*cmd, *options], capture_output=True, timeout=300)
        assert p.returncode == int(fail), (options, p.stderr)
        return json.loads((p.stderr if fail else p.stdout).splitlines()[-1])

    assert invoke("--plan")["frames"] == 64 and not out.exists()
    invoke("--width", "97", fail=True)
    assert not out.exists()
    assert invoke("--limit", "1")["event"] == "paused"
    frame = out/"frame_000.png"
    saved = frame.read_bytes()
    invoke("--resume", "--samples", "4", fail=True)
    frame.write_bytes(saved+b"X")
    invoke("--resume", fail=True)
    assert not (out/"frame_001.png").exists()
    frame.write_bytes(saved)
    stamp = frame.stat().st_mtime_ns
    assert invoke("--resume") == dict(event="complete", first=1, frames=64)
    assert stamp == frame.stat().st_mtime_ns and saved == frame.read_bytes()
    assert invoke("--resume")["first"] == 64
    frames = [read(out/f"frame_{i:03}.png", 96, 54) for i in range(64)]
    assert len(set(frames)) == 64
    wav = out/"tideglass.wav"
    with wave.open(str(wav)) as audio:
        assert audio.getparams()[:4] == (2, 2, 48000, 64*2000)
        pcm = audio.readframes(128000)
        assert len(pcm) == 512000 and any(pcm)
    prefix = [engine[1], "run", *engine[3:]]
    subprocess.run([*prefix, ROOT/"examples/creator/tideglass.nex", "64", "96", "1"],
                   check=True, cwd=folder, timeout=60)
    assert read(folder/"tideglass.png", 96, 54) == frames[0]
    return hashlib.sha256(b"".join(frames)+pcm).hexdigest()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("nex", type=Path)
    p.add_argument("--vm", type=Path)
    args = p.parse_args()
    routes = [["--nex", args.nex.resolve()]]
    if args.vm:
        routes.append(["--nex", args.vm.resolve(), "--native-core", ROOT/"cmd/nex/core.json"])
    hashes = []
    for engine in routes:
        with tempfile.TemporaryDirectory() as d:
            hashes.append(test(engine, Path(d)))
    assert len(set(hashes)) == 1, hashes
    print("PASS Tideglass", len(hashes), "routes, loop, resume, refusals, RGB24 + PCM", hashes[0])
