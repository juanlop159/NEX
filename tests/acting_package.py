"""Cine kit reproducibility, extractability and fail-closed integrity checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TOOL = Path('tools/acting/package_cine.py')


def invoke(root, *args, fail=False):
    proc = subprocess.run([sys.executable, '-I', '-B', root/TOOL, *args],
                          cwd=root.parent, capture_output=True, timeout=90)
    assert proc.returncode == (2 if fail else 0), (args, proc.stderr[:400])
    if not fail:
        return json.loads(proc.stdout)


def exercise(work, target):
    # The binary was built by CI. This test never modifies the checkout.
    first, second = work/'one.tgz', work/'two.tgz'
    opts = ['--target', target, '-o']
    receipt = invoke(ROOT, *opts, first)
    assert invoke(ROOT, *opts, second) == receipt
    assert first.read_bytes() == second.read_bytes()
    invoke(ROOT, *opts, second, fail=True)
    assert hashlib.sha256(second.read_bytes()).hexdigest() == receipt['sha256']
    paths = set()
    with tarfile.open(first, 'r:gz') as archive:
        for m in archive:
            path = PurePosixPath(m.name)
            assert m.isfile() and m.uid == m.gid == m.mtime == 0
            assert path.parts[0] == 'nex' and '..' not in path.parts and path not in paths
            assert m.mode in (0o644, 0o755)
            assert not (set(path.parts) & {'.git', '__pycache__', 'study', 'evidence'})
            assert path.suffix not in ('.safetensors', '.avi', '.mp4', '.wav', '.zip', '.pyc')
            out = work/path
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open('xb') as f:
                f.write(archive.extractfile(m).read())
            out.chmod(m.mode)
            paths.add(path)

    kit = work/'nex'
    meta = kit/'manifest.json'
    doc = json.loads(meta.read_bytes())
    assert doc['commit'] == receipt['commit'] and doc['target'] == target
    assert len(doc['files']) == len(paths) - 1 == receipt['files']
    assert [p.name for p in paths if p.suffix == '.png'] == ['subject.png']
    for item in ('accion viaje actua matiz cine rueda retrato nocturno plano encuadre entrega dirige ajusta').split():
        assert os.access(kit/item, os.X_OK)
    for name, desc in doc['files'].items():
        p = kit/name
        assert desc == dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                            mode=stat.S_IMODE(p.stat().st_mode), bytes=p.stat().st_size)
    assert invoke(kit, '--verify')['files'] == receipt['files']

    binary = kit/'bin'/('nex-' + target)
    binary.chmod(0o644)
    invoke(kit, '--verify', fail=True)
    binary.chmod(0o755)
    # Change the executable format while keeping its hash in the manifest
    # internally consistent. A digest alone cannot identify a target.
    original = binary.read_bytes()
    before = meta.read_bytes()
    altered = b'?' + original[1:]
    binary.write_bytes(altered)
    doc['files']['bin/nex-' + target]['sha256'] = hashlib.sha256(altered).hexdigest()
    meta.write_text(json.dumps(doc, sort_keys=True, indent=2) + '\n')
    invoke(kit, '--verify', fail=True)
    binary.write_bytes(original)
    meta.write_bytes(before)
    font = kit/'art/sketch/font.nex'
    font.rename(work/'font.nex')
    invoke(kit, '--verify', fail=True)
    (work/'font.nex').rename(font)
    text = font.read_bytes()
    font.write_bytes(text + b' ')
    invoke(kit, '--verify', fail=True)
    font.write_bytes(text)
    assert invoke(kit, '--verify')['target'] == target
    extra = kit/'extra.py'
    extra.write_bytes(b'')
    invoke(kit, '--verify', fail=True)
    extra.rename(work/'extra.py')
    font.rename(work/'font.nex')
    font.symlink_to(work/'font.nex')
    invoke(kit, '--verify', fail=True)
    print(json.dumps(dict(target=target, identical=True, files=receipt['files'],
                          bytes=receipt['bytes'], refusals=7)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', choices=['darwin-arm64', 'linux-amd64', 'linux-arm64'], required=True)
    parser.add_argument('--keep', type=Path, help='preserve test fixtures in a new directory')
    args = parser.parse_args()
    if not __debug__:
        parser.error('enable assertions')
    if args.keep:
        work = args.keep.resolve()
        work.mkdir()
        exercise(work, args.target)
    else:
        with tempfile.TemporaryDirectory() as temp:
            exercise(Path(temp).resolve(), args.target)


if __name__ == '__main__':
    main()
