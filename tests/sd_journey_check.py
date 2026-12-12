"""Independent full-graph oracle, staged journey and exact baseline parity."""
import math,pathlib,subprocess,sys,tempfile
from sd_unet_check import fixture,reference
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("sd_journey.nex").resolve(); data,p=fixture(); want=reference(p,False)
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"sd-unet-fixture.safetensors").write_bytes(data)
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=900)
            assert r.returncode==0,(mode,r.stderr,r.stdout[-1000:])
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS SD staged journey"
            got=list(map(float,lines[:-1])); assert len(got)==len(want)==224
            assert all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8) for a,b in zip(got,want))
            for n in (1,2,3):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS SD staged journey: 224 independent values, exact monolithic parity at seven cuts, three refusals")
if __name__=="__main__": main()
