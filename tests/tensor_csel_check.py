"""Independent exact convolution gather oracle, including repeated/out-of-order positions."""
import pathlib
import subprocess
import sys
import tempfile
from fractions import Fraction as F

def expected():
    out=[]
    for ci in (1,2,3):
        for co in (1,2,3):
            x=[F((i*7)%19-9,16) for i in range(9*ci)]
            w=[F((i*11)%23-11,32) for i in range(co*9*ci)]
            for p in (8,0,4,8,2):
                y,z=divmod(p,3)
                for c in range(co):
                    out.append(float(F(c-1,8)+sum((x[(iy*3+ix)*ci+ch]*w[(c*9+(iy-y+1)*3+ix-z+1)*ci+ch] for ch in range(ci) for iy in range(max(0,y-1),min(3,y+2)) for ix in range(max(0,z-1),min(3,z+2))),F(0))))
    return out

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("tensor_csel.nex").resolve()
    want=expected(); assert len(want)==90
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS batched selected convolution"
            assert list(map(float,lines[:-1]))==want,(mode,lines,want)
            for n,diag in ((1,"invalid position"),(2,"invalid position"),(3,"invalid position"),(4,"expected arrays"),(5,"shape or work limit"),(6,"nonfinite or unbounded input")):
                r=run(n); assert r.returncode==1 and not r.stdout and "tensor_csel: "+diag in r.stderr,(mode,n,r.stderr)
    print("PASS batched selected convolution: 90 exact values, 9 shapes, six refusals")
if __name__=="__main__": main()
