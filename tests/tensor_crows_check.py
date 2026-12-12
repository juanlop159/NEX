"""Independent rational oracle for contiguous spatial convolution blocks."""
import pathlib
import subprocess
import sys
import tempfile
from fractions import Fraction as F

def expected():
    out=[]
    for h in range(1,5):
        for w in range(1,6):
            for ci in range(1,4):
                for co in range(1,4):
                    x=[F((i*7+h+w)%19-9,8) for i in range(h*w*ci)]
                    k=[F((i*11+ci+co)%23-11,16) for i in range(co*9*ci)]
                    for y in range(h):
                        for xx in range(w):
                            for c in range(co):
                                acc=F(c-1,8)
                                for ch in range(ci):
                                    for iy in range(max(0,y-1),min(h,y+2)):
                                        for ix in range(max(0,xx-1),min(w,xx+2)):
                                            acc+=x[(iy*w+ix)*ci+ch]*k[(c*9+(iy-y+1)*3+ix-xx+1)*ci+ch]
                                out.append(float(acc))
    return out

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("tensor_crows.nex").resolve()
    want=expected()
    assert len(want)==2700
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines()
            assert lines[-1]=="PASS exact convolution spatial blocks"
            assert list(map(float,lines[:-1]))==want,(mode,len(lines),len(want))
            for n,diag in ((1,"invalid dimensions"),(2,"invalid dimensions"),(3,"invalid dimensions"),(4,"invalid dimensions"),(5,"shape or work limit"),(6,"nonfinite or unbounded input"),(7,"shape or work limit"),(8,"expected arrays")):
                r=run(n)
                assert r.returncode==1 and not r.stdout and "tensor_crows: "+diag in r.stderr,(mode,n,r.stderr)
    print(f"PASS spatial blocks: {len(want)} exact values, 180 shapes, eight refusals")
if __name__=="__main__": main()
