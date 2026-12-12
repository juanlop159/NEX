"""Exact rational asymmetric stride-two convolution oracle."""
import pathlib
import subprocess
import sys
import tempfile
from fractions import Fraction as F

def expected():
    out=[]
    for h in (2,4,6):
        for w in (2,4,6):
            for ci in (1,2,3):
                for co in (1,2,3):
                    x=[F((i*7+h+w)%19-9,8) for i in range(h*w*ci)]
                    k=[F((i*11+ci+co)%23-11,16) for i in range(co*9*ci)]
                    for y in range(h//2):
                        for xx in range(w//2):
                            for c in range(co):
                                acc=F(c-1,8)
                                for ch in range(ci):
                                    for iy in range(2*y,min(h,2*y+3)):
                                        for ix in range(2*xx,min(w,2*xx+3)):
                                            acc+=x[(iy*w+ix)*ci+ch]*k[(c*9+(iy-2*y)*3+ix-2*xx)*ci+ch]
                                out.append(float(acc))
    return out

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("tensor_down2.nex").resolve()
    want=expected()
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines()
            assert lines[-1]=="PASS direct stride-two convolution"
            assert list(map(float,lines[:-1]))==want,(mode,len(lines),len(want))
            for n,diag in ((1,"invalid dimensions"),(2,"shape or work limit"),(3,"nonfinite or unbounded input"),(4,"shape or work limit"),(5,"expected arrays")):
                r=run(n)
                assert r.returncode==1 and not r.stdout and "tensor_down2: "+diag in r.stderr,(mode,n,r.stderr)
    print(f"PASS direct stride-two: {len(want)} exact values, 81 shapes, five refusals")
if __name__=="__main__": main()
