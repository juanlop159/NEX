"""Packed multihead attention vs independent float64 softmax reference."""
import math
import pathlib
import subprocess
import sys
import tempfile

def expected():
    out=[]
    for heads in range(1,4):
        for d in range(1,5):
            for dv in range(1,5):
                q=[((i*7+heads)%19-9)/8 for i in range(2*heads*d)]
                k=[((i*11+d)%23-11)/16 for i in range(3*heads*d)]
                v=[((i*5+dv)%17-8)/8 for i in range(3*heads*dv)]
                for i in range(2):
                    for h in range(heads):
                        z=[math.fsum(q[(i*heads+h)*d+t]*k[(j*heads+h)*d+t] for t in range(d))/math.sqrt(d) for j in range(3)]
                        e=[math.exp(a-max(z)) for a in z]; den=math.fsum(e)
                        out.extend(math.fsum(e[j]/den*v[(j*heads+h)*dv+t] for j in range(3)) for t in range(dv))
    return out

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("tensor_mha.nex").resolve()
    want=expected()
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0)
            assert r.returncode==0,(mode,r.stdout,r.stderr)
            lines=r.stdout.splitlines()
            assert lines[-1]=="PASS packed multihead attention",(mode,lines[-1:])
            got=list(map(float,lines[:-1]))
            assert len(got)==len(want) and all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8) for a,b in zip(got,want)),(mode,len(got),len(want))
            for n,diag in ((1,"invalid dimensions"),(2,"shape or work limit"),(3,"nonfinite or unbounded input"),(4,"shape or work limit"),(5,"expected arrays")):
                r=run(n)
                assert r.returncode==1 and not r.stdout and "tensor_mha: "+diag in r.stderr,(mode,n,r.stdout,r.stderr)
    print(f"PASS packed MHA: {len(want)} activations, 48 shapes, five refusals, exact scalar differential")

if __name__=="__main__": main()
