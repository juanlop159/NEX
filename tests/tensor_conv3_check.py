"""Native 3x3 convolution differential gate with an exact Fraction oracle."""
import pathlib
import subprocess
import sys
import tempfile
from fractions import Fraction

def expected():
    result=[]
    for h in range(1,4):
        for width in range(1,4):
            for ci in range(1,6):
                for co in range(1,4):
                    x=[Fraction((i*7+h*3+width)%19-9,8) for i in range(h*width*ci)]
                    w=[Fraction((i*11+ci*3+co)%23-11,16) for i in range(co*9*ci)]
                    for y in range(h):
                        for xx in range(width):
                            for c in range(co):
                                acc=Fraction(c-1,8)
                                for iy in range(max(0,y-1),min(h,y+2)):
                                    for ix in range(max(0,xx-1),min(width,xx+2)):
                                        for ch in range(ci):
                                            acc+=x[(iy*width+ix)*ci+ch]*w[((c*3+iy-y+1)*3+ix-xx+1)*ci+ch]
                                result.append(float(acc))
    return result

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("tensor_conv3.nex").resolve()
    want=expected()
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0)
            assert r.returncode==0,(mode,r.stdout,r.stderr)
            lines=r.stdout.splitlines()
            assert lines[-1]=="PASS tensor_conv3 exact channels and padding",(mode,lines[-1:])
            assert list(map(float,lines[:-1]))==want,(mode,len(lines),len(want))
            for n,diag in ((1,"invalid dimensions"),(2,"shape or work limit"),(3,"nonfinite or unbounded input"),
                           (4,"shape or work limit"),(5,"expected arrays")):
                r=run(n)
                assert r.returncode==1 and not r.stdout and "tensor_conv3: "+diag in r.stderr,(mode,n,r.stdout,r.stderr)
    print(f"PASS tensor_conv3: {len(want)} exact outputs, 135 shapes, five refusals")

if __name__=="__main__": main()
