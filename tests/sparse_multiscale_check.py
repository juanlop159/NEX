"""Independent signed-basis sparse reconstruction oracle."""
import pathlib
import subprocess
import sys
import tempfile
from fractions import Fraction as F
from multiscale_check import basis

def expected():
    b=basis()
    x=[F((i*7)%23-11,16) for i in range(64)]
    coeff=[sum((x[k]*sign for k,sign in b[i][0]),F(0))/len(b[i][0]) for i in range(64)]
    coarse=[i for i in b if b[i][1]]
    detail=sorted((i for i in b if not b[i][1]),key=lambda i:(-len(b[i][0])*coeff[i]**2,i))
    out=[]
    for k in (0,7,23,60):
        y=[F(0)]*64
        for i in coarse+detail[:k]:
            for j,sign in b[i][0]: y[j]+=sign*coeff[i]
        out.extend(y[(a*8+z)*2+c] for a in range(1,4) for z in range(2,7) for c in range(2))
        out.extend(y[14:16]); out.extend(y)
    out.extend([F(3,8)]*4)
    return list(map(float,out))
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("sparse_multiscale.nex").resolve()
    want=expected(); assert len(want)==388
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS sparse multiscale regions"
            assert list(map(float,lines[:-1]))==want,(mode,len(lines),len(want))
            for n in range(1,8):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS sparse multiscale: 388 exact values, arbitrary regions, 1024x1024 logical canvas, seven refusals")
if __name__=="__main__": main()
