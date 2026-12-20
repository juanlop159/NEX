"""Check Lumen preview audio in the VM and interpreter with a raw-byte oracle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/lumen'))
from listen import PROGRAM, extract


def reject(error, call, *args):
    try:
        call(*args)
    except error:
        return
    raise AssertionError(f'accepted {args}')


def exercise(nex, src, folder):
    before = src.read_bytes()
    assert len(before) == 44 + 672000 * 4
    windows = [(0, 1), (42, 43), (43, 61), (146, 211), (279, 280), (0, 280)]
    stats = {}
    for mode in ('run', 'interpret'):
        start = time.monotonic()
        checks = []
        for first, stop in windows:
            path = folder / f'{mode} {first}-{stop}.wav'
            assert extract(nex, src, path, first, stop, mode) is None
            # Index the archived payload directly. Check both RIFF lengths and
            # compare the whole output, including all interleaved channel bytes.
            stride = len(before[44:]) // 280
            payload = before[44 + first * stride : 44 + stop * stride]
            header = bytearray(before[:44])
            struct.pack_into('<I', header, 4, 36 + len(payload))
            struct.pack_into('<I', header, 40, len(payload))
            assert path.read_bytes() == header + payload
            checks.append(hashlib.sha256(payload).hexdigest())
        stats[mode] = dict(seconds=time.monotonic()-start, pcm=checks)
        reject(FileExistsError, extract, nex, src, path, 1, 5, mode)
        assert path.read_bytes() == before
        # Challenge the NEX program itself, bypassing the Python guards.
        direct = folder / mode
        direct.mkdir()
        (direct/'source.path').write_bytes(os.fsencode(src.resolve()))
        for a, b in [('-1','2'), ('0.5','1'), ('1','1'), ('1','0'), ('1','280.5'), ('279','281')]:
            result = subprocess.run([nex, mode, PROGRAM, a, b], cwd=direct, capture_output=True,
                                    timeout=20, env=dict(os.environ, NEX_NO_UPDATE='1'))
            assert result.returncode and not (direct/'clip.wav').exists()
    assert stats['run']['pcm'] == stats['interpret']['pcm']

    bad = folder / 'refused.wav'
    for a, b in [(-1, 1), (1, 1), (8, 7), (280, 281), (1.5, 2), (0, True)]:
        reject(ValueError, extract, nex, src, bad, a, b)
    reject(ValueError, extract, nex, src, bad, 0, 1, 'check')
    reject(FileExistsError, extract, nex, src, src, 0, 1)
    linked = folder / 'linked.wav'
    linked.symlink_to(bad)
    reject(FileExistsError, extract, nex, src, linked, 0, 1)
    wrong = folder / 'wrong rate.wav'
    with wrong.open('xb') as f:
        f.write(before[:24] + struct.pack('<I', 44100) + before[28:44])
        f.truncate(len(before))
    short = folder / 'short.wav'
    short.write_bytes(before[:44])
    for mode in stats:
        for invalid in (wrong, short):
            reject(subprocess.CalledProcessError, extract, nex, invalid, bad, 0, 1, mode)
    assert not bad.exists() and src.read_bytes() == before
    return dict(windows=windows, source=hashlib.sha256(before).hexdigest(), engines=stats)


def check(args, folder):
    src = args.mix
    if src is None:
        src = folder / 'mix with spaces.wav'
        with wave.open(str(src), 'wb') as w:
            w.setparams((2, 2, 48000, 672000, 'NONE', ''))
            # Include the negative rail, asymmetric channels and opposite ends.
            w.writeframes(b''.join(struct.pack('<hh', -32768 + k, 32767 - k) * 2400
                                   for k in range(280)))
    print(json.dumps(exercise(args.nex.resolve(strict=True), src, folder), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex', type=Path)
    parser.add_argument('mix', type=Path, nargs='?', help='optional original 14 s Lumen WAV')
    parser.add_argument('--work', type=Path, help='retain outputs under this directory')
    args = parser.parse_args()
    if not __debug__:
        parser.error('enable assertions')
    if args.work:
        args.work.mkdir(parents=True, exist_ok=True)
        check(args, Path(tempfile.mkdtemp(prefix='audio ', dir=args.work)))
    else:
        with tempfile.TemporaryDirectory(prefix='audio ') as tmp:
            check(args, Path(tmp))
