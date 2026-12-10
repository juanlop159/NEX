"""Independent pixel dependency and rational convolution packed-layout oracle."""
import pathlib
import subprocess
import sys
import tempfile
from fractions import Fraction as F

def expected():
    h,w,ci,co=5,7,2,3
    x=[F((i*7)%19-9,16) for i in range(h*w*ci)]
    k=[F((i*11)%23-11,32) for i in range(co*9*ci)]
    def tile(y,x): return y//3*3+x//3
    out=[]
    for f in range(8):
        source={f} if f<6 else set() if f==6 else set(range(6))
        dirty=set()
        for y in range(h):
            for xx in range(w):
                if any(tile(a,z) in source for a in range(max(0,y-1),min(h,y+2)) for z in range(max(0,xx-1),min(w,xx+2))): dirty.add(tile(y,xx))
        positions=[]; meta=[]
        for t in sorted(dirty):
            meta.extend((t,len(positions)))
            positions.extend((y,xx) for y in range(h) for xx in range(w) if tile(y,xx)==t)
        out.extend((len(positions),len(dirty),*meta,len(positions)))
        for y,xx in positions:
            for c in range(co):
                out.append(F(c-1,8)+sum((x[(a*w+z)*ci+j]*k[(c*9+(a-y+1)*3+z-xx+1)*ci+j] for a in range(max(0,y-1),min(h,y+2)) for z in range(max(0,xx-1),min(w,xx+2)) for j in range(ci)),F(0)))
    return list(map(float,out))

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("packed_conv.nex").resolve()
    want=expected()
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS packed selected convolution"
            assert list(map(float,lines[:-1]))==want,(mode,len(lines),len(want))
            for n in range(1,6):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print(f"PASS packed convolution: {len(want)} exact values, eight masks, five refusals")
if __name__=="__main__": main()
