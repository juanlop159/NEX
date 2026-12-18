"""Independent stdlib oracle for NEX local texture transfer."""
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from nexvm_native import png_pixels


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    source = Path(__file__).resolve().parents[1]/'tools/neural/texture.nex'
    width,height = 128,64
    size = width*height*3
    base = bytes((i*73+54)%256 for i in range(size))
    alt = bytes((i*19+8)%256 if i%31>7 else b for i,b in enumerate(base))
    cmd = [str(Path(sys.argv[1]).resolve()),'run',str(source),str(width),str(height)]
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        (tmp/'base.rgb').write_bytes(base)
        (tmp/'alt.rgb').write_bytes(alt)
        subprocess.run(cmd,cwd=tmp,check=True,timeout=60,env=dict(os.environ,NEX_NO_UPDATE='1'))
        w,h,data = png_pixels((tmp/'texture.png').read_bytes())
        assert (w,h)==(width,height)
        # Brute-force every neighbourhood, including corners and saturated colours.
        diff = [sum((alt[i+c]-base[i+c])*v for c,v in enumerate([54,183,19]))/256
                for i in range(0,size,3)]
        for idx,d in enumerate(diff):
            y,x = divmod(idx,w)
            box = [diff[j*w+i] for j in range(max(0,y-4),min(h,y+5))
                   for i in range(max(0,x-4),min(w,x+5))]
            radius = min(10,abs(d))
            shift = math.floor(max(-radius,min(radius,d-sum(box)/len(box)))+.5)
            color = base[3*idx:3*idx+3]
            shift = max(-min(color),min(255-max(color),shift))
            assert data[3*idx:3*idx+3] == bytes(v+shift for v in color), (x,y)
        (tmp/'alt.rgb').write_bytes(alt[:-1])
        assert subprocess.run(cmd,cwd=tmp,timeout=60,capture_output=True,
                              env=dict(os.environ,NEX_NO_UPDATE='1')).returncode!=0
    print('PASS all 8192 RGB samples, clipped windows, chroma, truncation')


if __name__=='__main__':
    main()
