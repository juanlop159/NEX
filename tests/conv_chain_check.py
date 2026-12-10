"""Independent dense two-layer reference and intermediate change oracle."""
import math
import pathlib
import subprocess
import sys
import tempfile

H,W,C=9,11,2
def conv(x,k,b):
    out=[]
    for y in range(H):
        for z in range(W):
            for c in range(C):
                v=b[c]
                for a in range(max(0,y-1),min(H,y+2)):
                    for q in range(max(0,z-1),min(W,z+2)):
                        for j in range(C):
                            v+=x[(a*W+q)*C+j]*k[(c*9+(a-y+1)*3+q-z+1)*C+j]
                out.append(v)
    return out

def bridge(x,mode):
    if not mode: return [max(0,v) for v in x]
    mean=math.fsum(x)/len(x)
    den=math.sqrt(math.fsum((v-mean)**2 for v in x)/len(x)+1e-5)
    return [max(0,(v-mean)/den*(1+i%2*.25)+(.125 if i%2==0 else -.25)) for i,v in enumerate(x)]

def diff(a,b):
    changed={i//C for i,(x,y) in enumerate(zip(a,b)) if x!=y}
    def tile(y,x): return y//3*4+x//3
    src={tile(*divmod(i,W)) for i in changed}
    dirty=set()
    for y in range(H):
        for x in range(W):
            if any(tile(a,z) in src for a in range(max(0,y-1),min(H,y+2)) for z in range(max(0,x-1),min(W,x+2))):
                dirty.add(tile(y,x))
    return len(changed),sum(tile(y,x) in dirty for y in range(H) for x in range(W))

def expected():
    k0=[((i*11)%23-11)/32 for i in range(36)]
    k1=[((i*5)%17-8)/32 for i in range(36)]
    b0=[.125,.25]; b1=[-.125,.0625]
    out=[]
    for mode in (0,1):
        x=[((i*7)%19-9)/16 for i in range(H*W*C)]
        mid=bridge(conv(x,k0,b0),mode)
        for f in range(4):
            old=x.copy()
            if f==0: x[0]+=.5
            if f==2: x[-1]-=.25
            if f==3: x[0]-=.5
            a,p=diff(old,x)
            new=bridge(conv(x,k0,b0),mode)
            b,q=diff(mid,new)
            if f==0: assert (q==H*W) if mode else (q<H*W)
            out.extend((a,p,H*W if a else 0,b,q))
            out.extend(conv(new,k1,b1)); mid=new
    return out

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("conv_chain.nex").resolve()
    want=expected(); assert len(want)==1624
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS persistent convolution chain"
            got=list(map(float,lines[:-1])); assert len(got)==len(want)
            for i,(a,b) in enumerate(zip(got,want)):
                if i<812 or i%203<5: assert a==b,(mode,i,a,b)
                else: assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8),(mode,i,a,b)
            for n in range(1,7):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS persistent chain: 1624 values/metadata, local/global bridge, eight transitions, six refusals")
if __name__=="__main__": main()
