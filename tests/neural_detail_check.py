"""Linux/macOS, Python stdlib only. Test the NEX regional kernels and PNG boundary."""
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from nexvm_native import png_pixels

ROOT = Path(__file__).resolve().parents[1]


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    cmd = [str(Path(sys.argv[1]).resolve()), 'run', str(ROOT/'tools/neural/detail.nex')]
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)

        def run(mode, left=24, top=48, side=128, sigma=.5, ok=True):
            args = [mode, 256, 192, left, top, side, 17, sigma]
            proc = subprocess.run(cmd + list(map(str,args)), cwd=d, timeout=90,
                                  env=dict(os.environ, NEX_NO_UPDATE='1'), capture_output=True)
            assert (proc.returncode == 0) == ok, (args, proc.stderr)
            return proc.stdout

        def latent(x, y, c):
            return (x + 3*y + 4*c - 64) / 32

        raw = b''.join(struct.pack('<f', latent(x, y, c))
                       for y in range(24) for x in range(32) for c in range(4))
        (d/'base.f32').write_bytes(raw)
        result = list(map(float, run(0).strip()[1:-1].split()))
        assert len(result) == 4096
        seed = 17
        expected = []
        for i in range(0, len(result), 2):
            seed = seed*16807 % 2147483647
            radius = math.sqrt(-2*math.log(seed/2147483647))
            seed = seed*16807 % 2147483647
            angle = math.tau*seed/2147483647
            x = 3 + min(15, max(0, ((i//4)%32+.5)/2-.5))
            y = 6 + min(15, max(0, (i//128+.5)/2-.5))
            for offset, v in enumerate((math.cos(angle), math.sin(angle))):
                expected.append(latent(x,y,i%4+offset)+.5*radius*v)
        assert max(abs(a-b) for a,b in zip(expected,result)) < 1e-12
        run(0, left=136, ok=False)
        run(0, top=47, ok=False)
        run(0, side=96, ok=False)
        run(0, sigma=4, ok=False)
        (d/'base.f32').write_bytes(raw[:-1])
        run(0, ok=False)
        (d/'base.f32').write_bytes(struct.pack('<f',math.nan)*3072)
        run(0, ok=False)
        base = bytes([10,20,30]) * (256*192)
        patch = bytes((x + 2*y + c)%128 for y in range(256) for x in range(256)
                      for c in range(3))
        (d/'canvas.rgb').write_bytes(base)
        (d/'patch.rgb').write_bytes(patch[:-1])
        run(1, ok=False)
        (d/'patch.rgb').write_bytes(patch)
        run(1)
        w,h,rgb = png_pixels((d/'detail.png').read_bytes())
        assert (w,h) == (256,192)
        want = bytearray(base)
        for y in range(128):
            for x in range(128):
                t = min(1,min(y,x,127-x,127-y)/25.6)
                alpha = t*t*(3-2*t)
                for c in range(3):
                    v = sum(patch[((2*y+j)*256+2*x+i)*3+c]
                            for j in (0,1) for i in (0,1))/4
                    k = ((y+48)*256+x+24)*3+c
                    want[k] = math.floor(.5+((1-alpha)*base[k]+alpha*v))
        assert rgb == bytes(want)
    print('PASS 4096 lifted values, 7 refusals, 49152 RGB pixels including untouched exterior')


if __name__ == '__main__':
    main()
