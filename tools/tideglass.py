"""Render the original Tideglass loop with a trusted local NEX engine."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import wave

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "examples/creator/tideglass.nex"
AUDIO = ROOT / "examples/creator/tideglass_audio.nex"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nex", type=Path, required=True)
    parser.add_argument("--native-core", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--samples", type=int, choices=[1, 4], default=1)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    require(96 <= args.width <= 1024 and args.width % 16 == 0, "width 96..1024, multiple of 16")
    require(1 <= args.limit <= 64, "limit 1..64")
    exe = args.nex.resolve(strict=True)
    route = [exe, "run"]
    if args.native_core:
        route.append(args.native_core.resolve(strict=True))
    inputs = [exe, SCENE, AUDIO, ROOT/"lib/glass_sphere.nex", *route[2:]]
    height = args.width*9//16
    job = dict(schema="nex-tideglass/1", width=args.width, height=height, samples=args.samples,
               fps=24, frames=64, audio_samples=128000, rate=48000,
               native=bool(args.native_core), inputs=list(map(digest, inputs)))
    if args.plan:
        print(json.dumps(job))
        return
    out = args.out.resolve()
    if not args.resume:
        out.mkdir(parents=True)
    require(out.is_dir() and not args.out.is_symlink(), "invalid job folder")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        scratch = Path(tmp)

        def publish(src, dst):
            os.link(src, dst)
            src.unlink()

        def write(name, content):
            f = scratch/"entry"
            f.write_text(content)
            publish(f, out/name)

        manifest = json.dumps(job, sort_keys=True)+"\n"
        if args.resume:
            require((out/"job.json").read_text() == manifest, "changed job")
        else:
            write("job.json", manifest)
        with (out/"job.json").open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            names = [f"frame_{i:03}.png" for i in range(64)] + ["tideglass.wav"]
            start = 0
            for i, name in enumerate(names):
                target, receipt = out/name, out/(name+".sha256")
                require(not target.is_symlink() and not receipt.is_symlink(), "unexpected link")
                if receipt.exists():
                    require(i == start and receipt.read_text() == digest(target), "gap or changed output")
                    start += 1
                elif target.exists():
                    require(i == start, "unexpected uncommitted file")
            stop = min(64, start+args.limit)
            if stop == 64:
                stop = 65
            for i in range(start, stop):
                name = names[i]
                audio = i == 64
                cmd = [AUDIO] if audio else [SCENE, str(i), str(args.width), str(args.samples)]
                subprocess.run(route+cmd, cwd=tmp, check=True, stdout=subprocess.PIPE)
                f = scratch/("tideglass.wav" if audio else "tideglass.png")
                if audio:
                    with wave.open(str(f)) as wav:
                        require(wav.getparams()[:4] == (2, 2, 48000, 128000), "wrong audio format")
                else:
                    header = f.read_bytes()[:26]
                    require(header[:8] == b"\x89PNG\r\n\x1a\n" and
                            header[16:26] == args.width.to_bytes(4,"big")+height.to_bytes(4,"big")+b"\x08\x02",
                            "wrong PNG format")
                require(list(map(digest, inputs)) == job["inputs"], "inputs changed")
                h = digest(f)
                if (out/name).exists():
                    require(digest(out/name) == h, "uncommitted mismatch")
                    f.unlink()
                else:
                    publish(f, out/name)
                write(name+".sha256", h)
                print(json.dumps(dict(file=name, sha256=h)), flush=True)
            print(json.dumps(dict(event="complete" if stop == 65 else "paused",
                                  first=min(start,64), frames=min(stop,64))))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError, wave.Error) as error:
        raise SystemExit(json.dumps(dict(event="error", detail=str(error))))
