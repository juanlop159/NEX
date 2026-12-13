"""Stop a real local NEX sequence after a receipt. Exercise recovery and refusals."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from film_test_io import write

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def check(exe, d):
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def snapshot(folder):
        return {p.name: (digest(p), p.stat().st_mtime_ns) for p in folder.iterdir() if p.is_file()}

    def invoke(dest, *extra, fail=False):
        p = subprocess.run([*cmd, "--out", dest, *extra], capture_output=True, timeout=120)
        assert (p.returncode != 0) == fail, (p.stdout, p.stderr)
        return json.loads((p.stderr if fail else p.stdout).splitlines()[-1])

    source = d/"input"
    source.mkdir()
    for i in range(4):
        write(source/f"frame_{i:03}.png", 36, 24,
              bytes((k*31+i*47+k//11) % 256 for k in range(36*24*3)))
    shutil.copyfile(source/"frame_000.png", d/"train.png")
    subprocess.run([exe, "run", TOOLS/"vision_detail_train.nex", "0", "36", "24", "100"],
                   cwd=d, check=True, timeout=120)
    cmd = [sys.executable, "-B", TOOLS/"vision_detail_sequence.py", "--nex", exe,
           "--model", d/"detail.json", "--source", source]
    continuous, interrupted = d/"continuous", d/"interrupted"
    assert invoke(continuous)["end"] == 4
    with subprocess.Popen([*cmd, "--out", interrupted], stdout=subprocess.PIPE) as process:
        try:
            first = json.loads(process.stdout.readline())
            assert first["frame"] == 0
        finally:
            process.terminate()
            assert process.wait(timeout=10) == -15
    previous = snapshot(interrupted)
    receipt = interrupted/"done_000.json"
    assert receipt.exists()
    event = invoke(interrupted, "--resume")
    assert 1 <= event["first"] < 4 and event["end"] == 4
    final = snapshot(interrupted)
    assert final[receipt.name] == previous[receipt.name]
    assert final["frame_000.png"] == previous["frame_000.png"]
    assert {k: v[0] for k, v in final.items()} == {k: v[0] for k, v in snapshot(continuous).items()}
    assert invoke(interrupted, "--resume")["first"] == 4
    assert snapshot(interrupted) == final

    limited = d/"pause"
    assert invoke(limited, "--limit", "1")["event"] == "paused"
    for path in (source/"frame_003.png", d/"detail.json", limited/"frame_000.png", limited/"done_000.json"):
        saved = path.read_bytes()
        path.write_bytes(saved+b"x")
        before = snapshot(limited)
        invoke(limited, "--resume", fail=True)
        assert snapshot(limited) == before
        path.write_bytes(saved)
    invoke(limited, "--resume", "--adaptive", "0", fail=True)
    invoke(limited, fail=True)
    invoke(source/"nested", fail=True)
    assert not (source/"nested").exists()
    orphan = limited/"frame_001.png"
    shutil.copyfile(continuous/"frame_002.png", orphan)
    invoke(limited, "--resume", fail=True)
    assert not (limited/"done_001.json").exists()
    shutil.copyfile(continuous/orphan.name, orphan)
    assert invoke(limited, "--resume")["end"] == 4
    assert digest(orphan) == digest(continuous/orphan.name)
    assert all(digest(limited/p.name) == digest(p) for p in continuous.glob("frame_*.png"))
    print("PASS SIGTERM, exact recovery, frozen prefix, pause, verified orphan, 8 refusals")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nex", type=Path)
    with TemporaryDirectory() as directory:
        check(parser.parse_args().nex.resolve(strict=True), Path(directory))
