"""Independent masked softmax reference for packed online attention."""
import math
import pathlib
import subprocess
import sys
import tempfile

def expected():
    q=[((i*7)%19-9)/8 for i in range(18)]
    k=[((i*11)%23-11)/16 for i in range(30)]
    v=[((i*5)%17-8)/8 for i in range(20)]
    bounds=[(0,3),(1,1),(0,5),(1,4),(2,5),(2,5)]
    out=[]
    for row,(lo,hi) in enumerate(bounds):
        if lo==hi:
            out.extend((0.,0.)); continue
        h=row%2
        z=[math.fsum(q[row*3+t]*k[(j*2+h)*3+t] for t in range(3))/math.sqrt(3) for j in range(lo,hi)]
        e=[math.exp(a-max(z)) for a in z]; den=math.fsum(e)
        out.extend(math.fsum(p*v[(j*2+h)*2+t] for p,j in zip(e,range(lo,hi)))/den for t in range(2))
    return out*6

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("online_attention.nex").resolve()
    want=expected()
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=120)
            r=run(0)
            assert r.returncode==0,(mode,r.stdout,r.stderr)
            lines=r.stdout.splitlines()
            assert lines[-1]=="PASS packed online attention and causal windows",(mode,lines)
            got=list(map(float,lines[:-1]))
            assert len(got)==len(want) and all(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9) for a,b in zip(got,want)),(mode,got,want)
            for n in range(1,8):
                r=run(n)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr.lower(),(mode,n,r.stdout,r.stderr)
    print("PASS packed online attention: 72 activations, six block widths, causal and empty intervals, seven refusals")

if __name__=="__main__": main()
