"""Independent full rational convolution and per-pixel dirty support oracle."""
import pathlib
import subprocess
import sys
import tempfile
from fractions import Fraction as F

def expected():
    h,w,ci,co=9,11,2,2
    x=[F((i*7)%19-9,16) for i in range(h*w*ci)]
    k=[F((i*11)%23-11,32) for i in range(co*9*ci)]
    b=[F(1,8),F(-1,4)]
    def tile(y,x): return y//3*4+x//3
    out=[]; version=0
    for f in range(5):
        old=x.copy()
        if f==0: x[0]+=F(1,2); x[1]-=F(1,4)
        if f==2: x[(h*w-1)*ci]+=F(1,8)
        if f==3: x[(4*w+4)*ci+1]-=F(1,2); x[0]-=F(1,2)
        changed={i//ci for i in range(len(x)) if x[i]!=old[i]}
        source={tile(*divmod(i,w)) for i in changed}
        dirty=set()
        for y in range(h):
            for z in range(w):
                if any(tile(a,q) in source for a in range(max(0,y-1),min(h,y+2)) for q in range(max(0,z-1),min(w,z+2))): dirty.add(tile(y,z))
        version+=bool(changed)
        out.extend((len(changed),sum(tile(y,z) in dirty for y in range(h) for z in range(w)),len(dirty),version))
        for y in range(h):
            for z in range(w):
                for c in range(co):
                    out.append(b[c]+sum((x[(a*w+q)*ci+j]*k[(c*9+(a-y+1)*3+q-z+1)*ci+j] for a in range(max(0,y-1),min(h,y+2)) for q in range(max(0,z-1),min(w,z+2)) for j in range(ci)),F(0)))
    return list(map(float,out))

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("conv_session.nex").resolve()
    want=expected(); assert len(want)==1010
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS persistent convolution session"
            assert list(map(float,lines[:-1]))==want,(mode,len(lines),len(want))
            for n in range(1,7):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS persistent convolution session: 1010 exact values/metadata, five transitions, six refusals")
if __name__=="__main__": main()
