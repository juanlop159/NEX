"""Independent exact spatial convolution oracle including internal tile seams."""
import pathlib
import subprocess
import sys
import tempfile
from fractions import Fraction

def expected():
    weight=[Fraction((i*11)%23-11,16) for i in range(54)]
    bias=[Fraction(1,8),Fraction(-1,4),Fraction(1,16)]
    result=[]
    for h in range(1,5):
        for w in range(1,6):
            a=[Fraction((i*7+h*3+w)%19-9,8) for i in range(h*w*2)]
            vals=[]
            for y in range(h):
                for x in range(w):
                    for c in range(3):
                        acc=bias[c]
                        for iy in range(max(0,y-1),min(h,y+2)):
                            for ix in range(max(0,x-1),min(w,x+2)):
                                for t in range(2):
                                    acc+=a[(iy*w+ix)*2+t]*weight[((c*3+iy-y+1)*3+ix-x+1)*2+t]
                        vals.append(float(acc))
            result.extend(vals*3)
    return result

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("conv_tiles.nex").resolve()
    want=expected()
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0)
            assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines()
            assert lines[-1]=="PASS exact convolution halo tiles"
            assert list(map(float,lines[:-1]))==want,(mode,len(lines),len(want))
            for n in range(1,5):
                r=run(n)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print(f"PASS exact halo convolution: {len(want)} reference values, 60 configurations, four refusals")
if __name__=="__main__": main()
