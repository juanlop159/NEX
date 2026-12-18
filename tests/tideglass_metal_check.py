"""Compare a complete RGBA8 Metal stream to an existing NEX host job."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from film_test_io import read


def compare(job, stream):
    spec = json.loads((job / 'job.json').read_text())
    assert spec['schema'] == 'nex-tideglass/1' and spec['samples'] == 1
    assert spec['frames'] == 64 and spec['fps'] == 24
    w, h = spec['width'], spec['height']
    assert 96 <= w <= 1024 and w % 16 == 0 and h == w*9//16
    n = w*h*3
    frames = []
    digest = hashlib.sha256()
    with stream.open('rb') as src:
        for i in range(64):
            frame = job / f'frame_{i:03}.png'
            assert hashlib.sha256(frame.read_bytes()).hexdigest() == Path(str(frame)+'.sha256').read_text().strip()
            rgb = read(frame, w, h)
            raw = src.read(w*h*4)
            assert raw[3::4] == b'\xff'*(w*h)
            if i == 0:
                first = raw
            digest.update(raw)
            gpu = bytearray(n)
            for c in range(3):
                gpu[c::3] = raw[c::4]
            errors = [abs(a-b) for a,b in zip(rgb, gpu)]
            mse = sum(e*e for e in errors)/n
            frames.append(dict(frame=i, mae=sum(errors)/n, maximum=max(errors),
                               changed=n-errors.count(0), mse=mse))
        assert src.read(w*h*4) == first and not src.read(1), 'loop or stream length'
    mse = sum(f['mse'] for f in frames)/64
    print(json.dumps(dict(width=w, height=h, rgba64=digest.hexdigest(),
                          mae=sum(f['mae'] for f in frames)/64,
                          maximum=max(f['maximum'] for f in frames),
                          psnr=10*math.log10(255**2/mse) if mse else None,
                          changed=sum(f['changed'] for f in frames), frames=frames)))
    # New preview-only gate. Exact host/VM conformance remains separate.
    assert all(f['mae'] < 0.05 and f['mse'] < 1 for f in frames)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('job', type=Path)
    parser.add_argument('stream', type=Path)
    args = parser.parse_args()
    compare(args.job, args.stream)
