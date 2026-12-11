"""Exact extended convolution row/halo/scalar parity on clipped tile boundaries."""
import pathlib,subprocess,sys,tempfile
from fractions import Fraction
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("taesd_extended.nex").resolve()
    h,w,ci,co=17,19,2,3
    x=[Fraction(i*13%31-15,16) for i in range(h*w*ci)]
    weight=[Fraction(i*7%29-14,32) for i in range(co*9*ci)]
    bias=[Fraction(1,8),Fraction(-1,4),Fraction(1,16)]
    want=[float(bias[o]+sum(x[(yy*w+xx)*ci+i]*weight[((o*3+dy)*3+dx)*ci+i]
          for dy in range(3) for dx in range(3) for i in range(ci)
          for yy,xx in [(y+dy-1,z+dx-1)] if 0<=yy<h and 0<=xx<w))
          for y in range(h) for z in range(w) for o in range(co)]
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS extended TAESD convolution"
            assert list(map(float,lines[:-1]))==want
            for n in (1,2,3,4):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS TAESD extended: 969 exact dyadic values, scalar/row/halo parity, four refusals")
if __name__=="__main__": main()
