"""Independent high-precision DDPM posterior and schedule oracle."""
import decimal
import math
import pathlib
import subprocess
import sys
import tempfile
from decimal import Decimal as D

def expected():
    with decimal.localcontext() as ctx:
        ctx.prec=70
        a=[]; product=D(1)
        for i in range(1000):
            product*=1-(D("0.0001")+D("0.0199")*i/999)
            a.append(product)
        out=[750,500,250,0]+[float(a[i]) for i in (0,1,499,999)]
        x=[D(i-2)/2 for i in range(5)]
        e=[D(i-1)/4 for i in range(5)]
        noise=[D(2-i)/8 for i in range(5)]
        for t,p in ((999,998),(750,500),(1,0),(0,-1)):
            at=a[t]; ap=a[p] if p>=0 else D(1)
            alpha=at/ap
            for large in (0,1):
                for clip in (0,1):
                    clean=[(v-(1-at).sqrt()*z)/at.sqrt() for v,z in zip(x,e)]
                    if clip: clean=[max(D(-1),min(D(1),z)) for z in clean]
                    # Conditional normal posterior from Gaussian precision.
                    # For terminal t=0 the clean sample is returned directly.
                    if p<0:
                        mean=sample=clean
                    else:
                        posterior_var=1/(1/(1-ap)+alpha/(1-alpha))
                        mean=[posterior_var*(ap.sqrt()*z/(1-ap)+alpha.sqrt()*v/(1-alpha)) for v,z in zip(x,clean)]
                        sd=(1-alpha).sqrt() if large else posterior_var.sqrt()
                        sample=[m+sd*n for m,n in zip(mean,noise)]
                    out.extend(float(v) for v in clean+mean+sample)
        return out

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    source=pathlib.Path(__file__).with_name("ddpm.nex").resolve()
    want=expected()
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(source),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS discrete DDPM"
            got=list(map(float,lines[:-1]))
            assert len(got)==len(want) and all(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9) for a,b in zip(got,want)),(mode,got,want)
            for n in range(1,10):
                r=run(n)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS DDPM: 248 schedule and posterior values, 16 configurations, nine refusals")
if __name__=="__main__": main()
