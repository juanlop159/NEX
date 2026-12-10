"""Independent high precision schedule and deterministic DDIM oracle."""
from decimal import Decimal as D,localcontext
import math,pathlib,subprocess,sys,tempfile
def expected():
    with localcontext() as ctx:
        ctx.prec=70; a=[]; p=D(1); lo=D(".00085").sqrt(); hi=D(".012").sqrt()
        for i in range(1000):
            p*=1-(lo+(hi-lo)*D(i)/999)**2; a.append(p)
        out=[float(v) for i,v in enumerate(a) if i%37==0 or i==999]
        for steps in (4,8,16):
            times=[(steps-1-i)*(1000//steps)+1 for i in range(steps)]; out.extend(times)
            for i,t in enumerate(times):
                for end in (0,1):
                    ap=a[times[i+1]] if i+1<steps else (D(1) if end else a[0])
                    for j in range(6):
                        x=D(j-2)/4; eps=D(3-j)/8
                        clean=(x-(1-a[t]).sqrt()*eps)/a[t].sqrt()
                        nxt=ap.sqrt()*clean+(1-ap).sqrt()*eps
                        out.extend((float(clean),float(nxt)))
        return out
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("sd_schedule.nex").resolve(); want=expected()
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS scaled linear deterministic scheduler"
            got=list(map(float,lines[:-1])); assert len(got)==len(want)
            assert all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8) for a,b in zip(got,want))
            for n in (1,2,3,4):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print(f"PASS SD schedule: {len(want)} independent Decimal values and four refusals")
if __name__=="__main__": main()
