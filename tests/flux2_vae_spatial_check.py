"""Independent normalization, activation, upsampling and unpatch oracle."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
from flux2_vae_check import near,parse_rgb
from flux2_vae_oracle import groupnorm,silu,up,unpatch

ROOT=Path(__file__).resolve().parents[1]
CASES=((1,1,1,1,1),(1,3,4,2,2),(3,5,8,4,4),(5,7,16,7,1),
       (4,9,32,11,32),(7,3,12,32,3))

def expected(h,w,c,groups):
    x=[((i*13)%37-18)/16 for i in range(h*w*c)]
    gain=[1+((i*7)%13-6)/16 for i in range(c)]
    bias=[((i*11)%17-8)/32 for i in range(c)]
    packed=[((i*17)%41-20)/32 for i in range(h*w*4*c)]
    mean=[((i*3)%11-5)/16 for i in range(4*c)]
    var=[(i%7)/8 for i in range(4*c)]
    return silu(groupnorm(x,h,w,c,groups,gain,bias))+up(x,h,w,c)+unpatch(packed,h,w,c,mean,var)

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("nex",type=Path)
    a=p.parse_args();exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        def invoke(route,args,mode):
            return subprocess.run([str(exe),route,str(ROOT/"tools/creator_flux2_spatial_check.nex"),
                                   *map(str,(*args,mode))],cwd=tmp,capture_output=True,
                                  env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
        for args in CASES:
            h,w,c,tile,groups=args;want=expected(h,w,c,groups);outputs=[]
            for route in ("run","interpret"):
                proc=invoke(route,args,0);got=parse_rgb(proc,"NEX-FLUX2-SPATIAL/1")
                assert len(got)==9*h*w*c
                error=near(got,want)
                outputs.append(got)
                print(*args,route,"max_abs_error",error,flush=True)
            assert outputs[0]==outputs[1]
        for route in ("run","interpret"):
            # With the given ramp, the second pixel's normalized first
            # channel is positive, so affine normalization exceeds 1e100.
            for mode in (1,2):
                proc=invoke(route,(1,3,4,2,2),mode)
                assert proc.returncode!=0 and b"NEX-FLUX2-SPATIAL/1" not in proc.stdout
    print("PASS native fused activation and independent spatial layout, including invalid-input refusal")

if __name__=="__main__":main()
