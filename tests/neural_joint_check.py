"""Independent sampler for NEX latent joint motion, standard library only."""
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    source=Path(__file__).resolve().parents[1]/'tools/neural/joint.nex'
    exe=Path(sys.argv[1]).resolve()
    w,h=24,32
    values=list(range(w*h*4))
    data=struct.pack('<%df'%len(values),*values)
    with tempfile.TemporaryDirectory() as d:
        raw=Path(d)/'anchor.f32'
        raw.write_bytes(data)

        def run(angle,ok=True):
            r=subprocess.run([str(exe),'run',str(source),str(8*w),str(8*h),
                              '100','172','125',str(angle)],cwd=d,capture_output=True,
                             timeout=60,env=dict(os.environ,NEX_NO_UPDATE='1'))
            assert (r.returncode==0)==ok,r.stderr
            if ok:
                field,weights,flow = r.stdout.splitlines()
                assert len(flow[1:-1].split())==2*w*h
                y=[float(v) for v in field[1:-1].split()]
                mask=[float(v) for v in weights[1:-1].split()]
                assert len(mask)==w*h and min(mask)==0 and max(mask)==1
                assert len(y)==len(values)
                return y

        def smooth(z):
            t=min(1,max(0,z))
            return 3*t*t-2*t**3

        assert run(0)==values
        for angle in (-18,14,25):
            actual=run(angle)
            for i,v in enumerate(actual):
                y,x=divmod(i//4,w)
                dx,dy=8*x+4-100,8*y+4-172
                theta=math.radians(-angle*smooth(1-dy/64)*smooth((125-math.hypot(dx,dy))/48))
                pos=complex(dx,dy)*complex(math.cos(theta),math.sin(theta))
                u=min(w-1,max(0,(pos.real+96)/8))
                t=min(h-1,max(0,(pos.imag+168)/8))
                # A linear ramp is reproduced by the cubic kernel.
                assert abs(v-(4*(u+t*w)+i%4))<1e-10,(i,v,u,t)
        run(26,False)
        raw.write_bytes(data[:-1])
        run(14,False)
    print('PASS 12288 joint samples, two directions, no-op, bounds and truncation')


if __name__=='__main__':
    main()
