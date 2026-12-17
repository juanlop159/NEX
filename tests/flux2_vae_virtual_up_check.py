"""Independent spatial convolution reference for virtual upsampling."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
from flux2_vae_patch_cache_check import checkpoint
from flux2_vae_check import near,parse_rgb
from flux2_vae_oracle import conv,up

ROOT=Path(__file__).resolve().parents[1]
CASES=((1,1,2,3,3,1,3),(1,5,3,7,1,3,2),(3,5,4,5,3,7,2),
       (5,7,3,8,3,11,2),(16,16,32,5,3,32,2))

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("nex",type=Path);p.add_argument("--vision",action="store_true")
    p.add_argument("--case-index",type=int,choices=range(len(CASES)),help="isolate one zero-based case for diagnosis")
    a=p.parse_args();exe=a.nex.resolve(strict=True)
    cases=CASES if a.case_index is None else (CASES[a.case_index],)
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp);path=work/"conv-probe.safetensors"
        for h,w,ci,co,k,tile,panel in cases:
            weights,bias=checkpoint(path,ci,co,k,4);frozen=path.read_bytes()
            x=[((i*13)%37-18)/16 for i in range(h*w*ci)]
            want=conv(up(x,h,w,ci),2*h,2*w,ci,co,k,weights,bias)
            for backend in ((0,1,2) if a.vision else (0,)):
                outputs=[]
                for allow in (0,1):
                    for route in ("run","interpret"):
                        proc=subprocess.run([str(exe),route,str(ROOT/"tools/creator_flux2_virtual_up_check.nex"),
                            *map(str,(h,w,ci,co,k,tile,panel,backend,allow))],
                            cwd=work,capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
                        y=parse_rgb(proc,"NEX-FLUX2-VIRTUAL-UP/1")
                        error=near(y,want)
                        assert path.read_bytes()==frozen
                        outputs.append(y)
                        print(h,w,ci,co,k,tile,panel,backend,allow,route,"max_abs_error",error,flush=True)
                assert all(y==outputs[0] for y in outputs[1:])
    if a.case_index is not None:print("DIAGNOSTIC subset only",a.case_index)
    print("PASS virtual/materialized convolution, all schedules, independent oracle and checkpoint preservation")
if __name__=="__main__":main()
