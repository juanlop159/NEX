"""Independent pixel-support union, tile copy count, and rational dense oracle."""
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
    out=[]
    for f in range(6):
        old=x.copy()
        if f==0: x[0]+=F(1,2); x[1]-=F(1,4)
        if f==2: x[(4*w+4)*ci]+=F(1,8); x[(4*w+5)*ci+1]-=F(1,4)
        if f==3: x[(h*w-1)*ci]+=F(1,2)
        if f==4:
            for i in range(h*w): x[i*ci]+=F(1,8)
        src={divmod(i//ci,w) for i,(a,z) in enumerate(zip(old,x)) if a!=z}
        pix={(y,z) for y in range(h) for z in range(w) if any(abs(a-y)<=1 and abs(q-z)<=1 for a,q in src)}
        tiles={tile(y,z) for y,z in pix}
        src_tiles={tile(y,z) for y,z in src}
        coarse={tile(y,z) for y in range(h) for z in range(w) if any(tile(a,q) in src_tiles for a in range(max(0,y-1),min(h,y+2)) for q in range(max(0,z-1),min(w,z+2)))}
        out.extend((len(src),len(pix),len(tiles),len(pix),sum(tile(y,z) in coarse for y in range(h) for z in range(w))))
        for y in range(h):
            for z in range(w):
                for c in range(co):
                    out.append(b[c]+sum((x[(a*w+q)*ci+j]*k[(c*9+(a-y+1)*3+q-z+1)*ci+j] for a in range(max(0,y-1),min(h,y+2)) for q in range(max(0,z-1),min(w,z+2)) for j in range(ci)),F(0)))
    return list(map(float,out))
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("pixel_conv_session.nex").resolve()
    saturated=src.with_name("pixel_saturated_support.nex")
    want=expected(); assert len(want)==1218
    assert want[:5]==[1,4,1,4,36]
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS pixel selective convolution session"
            assert list(map(float,lines[:-1]))==want,(mode,len(lines),len(want))
            for n in range(1,4):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
            r=subprocess.run(prefix+[str(saturated)],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0 and r.stdout.strip()=="PASS saturated convolution support, sparse recovery, no-op and immutable prior state",(mode,r.stdout,r.stderr)
    print("PASS pixel selective session: 1218 exact values/metadata, six transitions, three refusals")
    print("PASS saturated support: full, local recovery, no-op")
if __name__=="__main__": main()
