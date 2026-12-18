"""Exercise real TAESD in the hosted NEX VM on a 4x4 deterministic fixture.
Stdlib only. No U-Net, CLIP, user prompts, or model upload. The reference RGB
digest is computed from taesd_check.reference(weights,4,return_values=True)
using the same 8-bit rounding as taesd_check.py.
"""
import argparse
import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile
import urllib.request

from nexvm_native import png_pixels
from taesd_check import SHA, URL, ROOT

EXPECTED = '8eae94ce4012ba7981b0764ee9193a7fdcc6cdfb33e12af21f40c3475bfff552'


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex', type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--weights', type=Path)
    source.add_argument('--download', action='store_true')
    a = p.parse_args()
    with (urllib.request.urlopen(URL, timeout=60) if a.download else a.weights.open('rb')) as f:
        raw = f.read(6*1024*1024)
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise SystemExit('wrong decoder digest')
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d/'taesd_decoder.safetensors').write_bytes(raw)
        src = ROOT/'tests/image_external/taesd_large_decode.nex'
        lines = subprocess.check_output([str(a.nex.resolve()),'run',str(src),'4'],
                                        cwd=d, timeout=180, text=True,
                                        env=dict(os.environ,NEX_NO_UPDATE='1')).splitlines()
        assert len(lines) == 3073 and lines[-1] == 'PASS TAESD decoder'
        assert all(math.isfinite(float(x)) for x in lines[:-1])
        w,h,pixels = png_pixels((d/'taesd-preview.png').read_bytes())
        assert (w,h) == (32,32) and hashlib.sha256(pixels).hexdigest() == EXPECTED
    print('PASS NEX decoder RGB 32x32', EXPECTED)


if __name__ == '__main__':
    main()
