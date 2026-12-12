"""Independent spatial group statistics and stable activation oracle."""
import math
import pathlib
import subprocess
import sys
import tempfile

def expected():
    out=[]
    for fixture in range(3):
        x=[((i*7)%19-9)/8 for i in range(48)]
        if fixture==1: x=[.25]*48
        if fixture==2: x=[v*1e40 for v in x]
        for groups in (1,2,4,8):
            width=8//groups; y=[0.]*48
            for g in range(groups):
                idx=[i*8+c for i in range(6) for c in range(g*width,(g+1)*width)]
                mean=math.fsum(x[i] for i in idx)/len(idx)
                var=math.fsum((x[i]-mean)**2 for i in idx)/len(idx)
                for i in idx:
                    c=i%8; bias=(c-4)*40 if fixture==2 else (c-4)/16
                    z=(x[i]-mean)/math.sqrt(var+1e-6)*(1+c/8)+bias
                    y[i]=z/(1+math.exp(-z)) if z>=0 else z*math.exp(z)/(1+math.exp(z))
            out.extend(y)
    return out

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("tensor_gsilu.nex").resolve()
    want=expected(); assert len(want)==576
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS exact fused GroupNorm SiLU"
            got=list(map(float,lines[:-1]))
            assert len(got)==len(want) and all(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9) for a,b in zip(got,want)),(mode,max(abs(a-b) for a,b in zip(got,want)))
            for n,diag in ((1,"invalid dimensions"),(2,"invalid dimensions"),(3,"invalid dimensions"),(4,"shape or work limit"),(5,"nonfinite or unbounded input"),(6,"shape or work limit"),(7,"expected arrays")):
                r=run(n)
                assert r.returncode==1 and not r.stdout and "tensor_gsilu: "+diag in r.stderr,(mode,n,r.stderr)
    print("PASS fused GroupNorm SiLU: 576 values, twelve configurations, seven refusals")
if __name__=="__main__": main()
