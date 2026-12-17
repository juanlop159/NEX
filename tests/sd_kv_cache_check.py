"""Independent budget accounting and exact cached/uncached trajectory parity."""
import math,pathlib,subprocess,sys,tempfile
from sd_unet_check import fixture
from sd_sampler_check import expected
def plan(widths,nk,budget):
    used=0; count=0
    for width in widths:
        size=2*8*nk*width
        if used+size<=budget:
            used+=size; count+=1
    return used,count
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("sd_kv_cache.nex").resolve()
    data,p=fixture()
    widths=[4,4,6,6,8,8,8,8,8,8,6,6,6,4,4,4]
    real=[320,320,640,640,1280,1280,1280,1280,1280,1280,640,640,640,320,320,320]
    full=list(plan(real,77,67108864)); assert full==[15375360,16]
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"sd-unet-fixture.safetensors").write_bytes(data)
        for mode,prefix in variants:
            for n,scale,pb,nb in ((0,2,256,256),(4,0,0,16384),(5,1,16384,0)):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=900)
                assert r.returncode==0,(mode,n,r.stderr,r.stdout[-1000:])
                lines=r.stdout.splitlines(); assert lines[-1]=="PASS job-local SD KV cache"
                got=list(map(float,lines[:-1])); assert len(got)==143+(3 if n==0 else 0),(mode,n,len(got))
                assert got[:2]==full
                ref=expected(p,scale); want=ref[11:]+ref[1:11]
                assert all(math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-8) for a,b in zip(got[2:140],want)),(mode,n)
                a,b=plan(widths,3,pb); c,d=plan(widths,2,nb)
                assert got[140:143]==[a+c,b+d,b+d],(mode,n,got[140:143])
                if n==0:
                    a,b=plan(widths,3,8192); c,d=plan(widths,2,8192)
                    assert got[143:]==[a+c,b+d,b+d]
            if command is None:
                for n,pairs in ((6,16),(7,16),(8,32)):
                    r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=900)
                    assert r.returncode==0,(mode,n,r.stderr)
                    lines=r.stdout.splitlines()
                    assert lines[-1]=="PASS cross-frame SD KV cache"
                    assert list(map(float,lines[2:-1]))==[pairs,pairs,2*pairs],(mode,n,lines)
            for n in (1,2,3):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS SD KV cache: exact cached/uncached latents and traces, independent budget oracle, new-job isolation and three refusals")
if __name__=="__main__": main()
