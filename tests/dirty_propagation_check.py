"""Independent per-pixel receptive-field union and rational convolution."""
import pathlib
import subprocess
import sys
import tempfile
from fractions import Fraction as F

H,W,TH,TW,COLS=9,11,3,3,4
def tile(y,x): return (y//TH)*COLS+x//TW
def tiles_for(source,ry,rx):
    dirty=set()
    for y in range(H):
        for x in range(W):
            if any(tile(iy,ix) in source for iy in range(max(0,y-ry),min(H,y+ry+1)) for ix in range(max(0,x-rx),min(W,x+rx+1))):
                dirty.add(tile(y,x))
    return dirty
def expected():
    out=[]
    for f in range(13):
        source={f} if f<12 else set()
        for r in range(3):
            dirty=tiles_for(source,r,r*2)
            out.extend(int(t in dirty) for t in range(12))
        for j in range(12): out.extend((int(bool(source)),int(j in source|{0})))
    x=[F((i*7)%19-9,16) for i in range(H*W*2)]
    x[(W+1)*2]+=F(1,2); x[(2*W+2)*2+1]-=F(1,4)
    k=[F((i*11)%23-11,32) for i in range(36)]
    bias=[F(1,8),F(-1,4)]
    dirty=tiles_for({0},1,1)
    positions=sum(tile(y,x) in dirty for y in range(H) for x in range(W))
    assert positions==36
    out.extend((positions,len(dirty)))
    for t in sorted(dirty):
        values=[]
        for y in range(H):
            for xx in range(W):
                if tile(y,xx)!=t: continue
                for c in range(2):
                    value=bias[c]
                    for ch in range(2):
                        for iy in range(max(0,y-1),min(H,y+2)):
                            for ix in range(max(0,xx-1),min(W,xx+2)):
                                value+=x[(iy*W+ix)*2+ch]*k[(c*9+(iy-y+1)*3+ix-xx+1)*2+ch]
                    values.append(value)
        out.extend([t,len(values),*values])
    return list(map(float,out))

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("dirty_propagation.nex").resolve()
    want=expected(); assert len(want)==862
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS local neural dependency propagation"
            assert list(map(float,lines[:-1]))==want,(mode,len(lines),len(want))
            for n in range(1,6):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS local dependency propagation: 862 exact values, 36/99 convolution positions, five refusals")
if __name__=="__main__": main()
