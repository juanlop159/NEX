"""Exact-rational GEMM oracle; every output column retains scalar reduction order."""
import pathlib
import subprocess
import sys
import tempfile
from fractions import Fraction

def expected():
    result=[]
    for m in range(1,4):
        for k in range(1,6):
            for n in range(1,8):
                x=[Fraction((i*7+m*3+k)%19-9,8) for i in range(m*k)]
                w=[Fraction((i*11+n*3+k)%23-11,16) for i in range(k*n)]
                result.extend(float(sum(x[i*k+t]*w[t*n+j] for t in range(k)))
                              for i in range(m) for j in range(n))
    return result

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("tensor_gemm.nex").resolve()
    want=expected()
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0)
            assert r.returncode==0,(mode,r.stdout,r.stderr)
            lines=r.stdout.splitlines()
            assert lines[-1]=="PASS tensor_gemm exact lanes and odd tails",(mode,lines[-1:])
            assert list(map(float,lines[:-1]))==want,(mode,len(lines),len(want))
            for n,diag in ((1,"invalid dimensions"),(2,"invalid dimensions"),(3,"shape or work limit"),
                           (4,"nonfinite or unbounded input"),(5,"shape or work limit"),(6,"expected arrays")):
                r=run(n)
                assert r.returncode==1 and not r.stdout and "tensor_gemm: "+diag in r.stderr,(mode,n,r.stdout,r.stderr)
    print(f"PASS tensor GEMM: {len(want)} exact dyadic outputs, 105 shapes, six refusals")

if __name__=="__main__": main()
