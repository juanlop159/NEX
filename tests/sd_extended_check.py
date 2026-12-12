"""Hosted 32x32 reduced-width staged graph and independent original-width admission ledger.
No full-resolution original checkpoint execution claim."""
import math,pathlib,subprocess,sys,tempfile
from decimal import Decimal
from sd_plan_check import reference as plan
from sd_unet_check import fixture,reference
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve(); src=ROOT/"tests/sd_extended.nex"
    data,p=fixture(); expected=plan(32,77,4_000_000_000)
    base=plan(32,77); assert base[5]==4 and expected[5]==0 and base[1]==expected[1]
    assert expected[0]==0 # unchanged baseline shape flag
    want=reference(p,False,side=32); assert len(want)==2144
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"sd-unet-fixture.safetensors").write_bytes(data)
        for mode in ("run","interpret"):
            r=subprocess.run([str(exe),mode,str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=1800)
            assert r.returncode==0,(mode,r.stderr,r.stdout[-1000:])
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS SD extended staged envelope"
            got=[int(Decimal(v)) for v in lines[:263]]; assert got==expected,(mode,got,expected)
            out=list(map(float,lines[263:-1])); assert len(out)==len(want)
            for i,(a,b) in enumerate(zip(out,want)):
                assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8),(mode,i,a,b)
            for n in (1,2,3,4):
                r=subprocess.run([str(exe),mode,str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                # mode 4 has already printed the resource ledger before refusal.
                assert r.returncode==1 and "assert" in r.stderr,(mode,n,r.stderr)
                assert (not r.stdout) if n!=4 else len(r.stdout.splitlines())==263
    print("PASS SD extended: 263 static values, 2144 independent 32-side reduced-width outputs, four refusals")
if __name__=="__main__": main()
