"""Independent rational target-gather oracle for forward splatting and depth."""
import pathlib
import subprocess
import sys
import tempfile
from fractions import Fraction as F

def expected():
    h,w,c=3,4,2; n=h*w
    x=[(F(i-3,8),F(i*3-4,16)) for i in range(n)]
    out=[]
    for fixture in range(4):
        dest=[]; confidence=[]; depth=[]
        for i in range(n):
            y,xx=map(F,divmod(i,w))
            if fixture==1: xx+=1
            if fixture==2: y+=F(i%3-1,2); xx+=F(i%4-1,2)
            if fixture==3: y=xx=F(0)
            dest.append((y,xx))
            confidence.append(F(i%4,4) if fixture==2 else F(1))
            depth.append(1+F(i%3,2))
        features=[]; masses=[]; nearest=[]; resolved=[]
        for q in range(n):
            y,xx=divmod(q,w)
            # Gather at this target, not source->target scatter as in NEX.
            candidates=[]
            for i,(sy,sx) in enumerate(dest):
                weight=confidence[i]*max(F(0),1-abs(y-sy))*max(F(0),1-abs(xx-sx))
                if weight>0: candidates.append((i,weight))
            z=min((depth[i] for i,_ in candidates),default=F(0))
            visible=[(i,weight) for i,weight in candidates if depth[i]-z<=(F(1,2) if fixture==2 else 0)]
            mass=sum((weight for _,weight in visible),F(0))
            a=[sum((weight*x[i][ch] for i,weight in visible),F(0))/mass if mass else F(0) for ch in range(c)]
            gate=min(F(1),mass)*F(q%3,2)
            fresh=(F(1,2),F(-1,4))
            features.extend(a); masses.append(mass); nearest.append(z)
            resolved.extend((1-gate)*fresh[ch]+gate*a[ch] for ch in range(c))
        out.extend(map(float,features+masses+nearest+resolved))
    return out

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    source=pathlib.Path(__file__).with_name("motion_transport.nex").resolve()
    want=expected(); assert len(want)==288
    import math
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(source),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS visibility-aware motion transport"
            got=list(map(float,lines[:-1]))
            assert len(got)==len(want) and all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8) for a,b in zip(got,want)),(mode,got,want)
            for n in range(1,7):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS visibility-aware motion transport: 288 reference values, identity/translation/subpixel/occlusion, six refusals")
if __name__=="__main__": main()
