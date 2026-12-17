"""Focused cache A/B and independent global dense attention reference."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import tempfile
from flux2_vae_check import near,parse_rgb

ROOT=Path(__file__).resolve().parents[1]
CASES=((1,1,4,1),(2,3,5,6),(3,5,8,4),(5,7,16,7),(4,9,7,11))

def oracle(h,w,c):
    n=h*w
    q=[((i*13)%37-18)/16 for i in range(n*c)]
    k=[((i*17)%41-20)/32 for i in range(n*c)]
    v=[((i*19)%43-21)/16 for i in range(n*c)]
    result=[]
    for r in range(n):
        scores=[math.fsum(q[r*c+j]*k[s*c+j] for j in range(c))/math.sqrt(c) for s in range(n)]
        top=max(scores);p=[math.exp(x-top) for x in scores];den=math.fsum(p)
        for j in range(c):
            result.append(math.fsum(p[s]*v[s*c+j] for s in range(n))/den)
    return result

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("nex",type=Path);p.add_argument("--vision",action="store_true")
    a=p.parse_args();exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        for h,w,c,tile in CASES:
            want=oracle(h,w,c);outputs={}
            for backend in ((0,1,2) if a.vision else (0,)):
                for route in ("run","interpret"):
                    proc=subprocess.run([str(exe),route,str(ROOT/"tools/creator_flux2_key_cache_check.nex"),*map(str,(h,w,c,tile,backend))],
                        cwd=tmp,capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
                    y=parse_rgb(proc,"NEX-FLUX2-KEY-CACHE/1")
                    error=near(y,want)
                    outputs[backend,route]=y
                    print(h,w,c,tile,backend,route,"max_abs_error",error,flush=True)
                assert outputs[backend,"run"]==outputs[backend,"interpret"]
    print("PASS exact cached/uncached comparison, dense oracle and cache policy boundaries")

if __name__=="__main__":main()
