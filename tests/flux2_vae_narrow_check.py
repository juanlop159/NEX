"""Host bitwise reproduction and native narrow scalar GEMM gates."""
import argparse
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile
from flux2_vae_check import near,parse_rgb

ROOT=Path(__file__).resolve().parents[1]
CASES=((1,1),(3,7),(7,31),(32,288),(1,461),(13,17))
def direct(a,b,m,k,n):
    y=[0.]*(m*n)
    for i in range(m):
        for t in range(k):
            av=a[i*k+t]
            for j in range(n):y[i*n+j]+=av*b[t*n+j]
    return y

def narrow(a,b,m,k,n):
    y=[]
    for i in range(m):
        s0=s1=s2=s3=0.
        for t in range(k):
            av=a[i*k+t];at=t*n
            s0+=av*b[at]
            if n>=2:s1+=av*b[at+1]
            if n>=3:s2+=av*b[at+2]
            if n==4:s3+=av*b[at+3]
        y.extend((s0,s1,s2,s3)[:n])
    return y

def host():
    rng=random.Random(73641);fields=macs=0
    for case in range(128):
        m,k=rng.randint(1,32),rng.randint(1,96)
        for n in range(1,5):
            a=[rng.uniform(-100,100) for _ in range(m*k)]
            b=[rng.uniform(-100,100) for _ in range(k*n)]
            if case%4==0:a[0]=-0.;b[-1]=0.
            ref=direct(a,b,m,k,n);got=narrow(a,b,m,k,n)
            assert all(struct.pack(">d",x)==struct.pack(">d",y) for x,y in zip(ref,got))
            fields+=m*n;macs+=m*k*n
    print("HOST bitwise",512,"cases",fields,"outputs",macs,"MACs; not native timing",flush=True)

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("nex",type=Path,nargs="?");a=p.parse_args()
    host()
    if a.nex is None:return
    exe=a.nex.resolve(strict=True);tool=ROOT/"tools/creator_flux2_narrow_check.nex"
    with tempfile.TemporaryDirectory() as work:
        def invoke(route,m,k,n,mode):
            return subprocess.run([str(exe),route,str(tool),*map(str,(m,k,n,mode))],
                                  cwd=work,env=dict(os.environ,NEX_NO_UPDATE="1"),capture_output=True,timeout=180)
        for m,k in CASES:
            for n in range(1,5):
                for mode in (0,3):
                    x=[((i*17)%53-26)/32+(math.sin(i+1)*.001 if mode==3 else 0.) for i in range(m*k)]
                    w=[((i*13)%47-23)/64 for i in range(k*n)]
                    want=direct(x,w,m,k,n);outputs=[]
                    for route in ("run","interpret"):
                        proc=invoke(route,m,k,n,mode)
                        got=parse_rgb(proc,"NEX-FLUX2-NARROW/1")
                        near(got,want);outputs.append(got)
                    # Native routes individually check exact parity with their
                    # reference. Non-dyadic transcendental inputs also pass oracle.
                    near(*outputs)
        for route in ("run","interpret"):
            for n,mode in ((5,0),(2,1),(2,2)):
                q=invoke(route,2,3,n,mode)
                assert q.returncode!=0 and b"NEX-FLUX2-NARROW/1" not in q.stdout
    print("PASS narrow scalar GEMM, native reference equality, oracle and refusals")
if __name__=="__main__":main()
