"""Independent subset-sum DP oracle for global cache allocation."""
import math,pathlib,subprocess,sys,tempfile
from decimal import Decimal
from sd_unet_check import fixture
from sd_sampler_check import expected
WIDTHS=[320,320,640,640,1280,1280,1280,1280,1280,1280,640,640,640,320,320,320]
def optimum(widths,np,nn,scale,budget):
    # DP by attainable byte total; independent of width grouping.
    possible={0:0}
    costs=[16*np*c for c in widths] if scale!=0 else []
    if scale!=1: costs += [16*nn*c for c in widths]
    for cost in costs:
        for total,count in list(possible.items()):
            if total+cost<=budget:
                possible[total+cost]=max(possible.get(total+cost,-1),count+1)
    b=max(possible); return b,possible[b]
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("sd_cache_opt.nex").resolve()
    data,p=fixture(); ref=expected(p,2); want=ref[11:]+ref[1:11]
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"sd-unet-fixture.safetensors").write_bytes(data)
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=900)
            assert r.returncode==0,(mode,r.stderr,r.stdout[-1000:])
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS global SD KV allocation"
            assert len(lines)==648+141+1
            i=0
            for scale in (0,1,2):
                for budget in (0,10240,400000,2000000,16000000,33554432):
                    total=count=0
                    for nk,active in ((77,scale!=0),(2,scale!=1)):
                        b,k,*mask=[int(Decimal(v)) for v in lines[i:i+18]]; i+=18
                        assert all(v in (0,1) for v in mask) and k==sum(mask)
                        assert b==sum(16*nk*c*v for c,v in zip(WIDTHS,mask))
                        assert active or b==0
                        total+=b; count+=k
                    assert (total,count)==optimum(WIDTHS,77,2,scale,budget),(mode,scale,budget,total,count)
            got=list(map(float,lines[i:-1])); assert len(got)==141
            assert all(math.isclose(x,y,abs_tol=1e-8,rel_tol=1e-8) for x,y in zip(got[:138],want))
            b,k=optimum([4,4,6,6,8,8,8,8,8,8,6,6,6,4,4,4],3,2,2,512)
            assert got[138:]==[b,k,k]
            for n in (1,2,3):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS SD global cache: 18 exact allocation optima, 138 trajectory values, three refusals")
if __name__=="__main__": main()
