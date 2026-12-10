"""Independent rational marginal oracle; no checkpoint required."""
from fractions import Fraction as F
import math,pathlib,subprocess,sys,tempfile
def expected():
    out=[]
    for f in range(3):
        for a,b in ((F(3,5),F(4,5)),(F(4,5),F(3,5)),(F(1),F(0))):
            for i in range(12):
                keep=f==2 or (f==1 and i//2%2==0)
                out.append(float(a*F(i-6,8)+b*F(i-2,4)) if keep else i-5)
    return out
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("masked_diffusion.nex").resolve(); want=expected()
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS masked diffusion anchor contract"
            got=list(map(float,lines[:-1])); assert len(got)==len(want)==108
            assert all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8) for a,b in zip(got,want))
            for n in (1,2,3,4):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS masked diffusion: 108 independent values, exact no-op and four refusals")
if __name__=="__main__": main()
