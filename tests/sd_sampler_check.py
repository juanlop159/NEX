"""Independent scalar full-graph DDIM trajectory, two contexts, no real weights."""
import math,pathlib,subprocess,sys,tempfile
from sd_unet_check import fixture,reference
def expected(p,scale):
    a=[]; prod=1.; lo=math.sqrt(.00085); hi=math.sqrt(.012)
    for i in range(1000):
        prod*=1-(lo+(hi-lo)*i/999)**2; a.append(prod)
    x=[(i*7%31-15)/16 for i in range(128)]
    pos=[[(i*11%23-11)/16 for i in range(r*5,r*5+5)] for r in range(3)]
    neg=[[(i*3%17-8)/16 for i in range(r*5,r*5+5)] for r in range(2)]
    trace=[]; total=0
    for t,prev in ((501,1),(1,-1)):
        def eps(ctx): return reference(p,False,initial=x,timestep=t,context=ctx)[96:]
        calls=1
        if scale==0: e=eps(neg)
        elif scale==1: e=eps(pos)
        else:
            u,v=eps(neg),eps(pos); e=[a+scale*(b-a) for a,b in zip(u,v)]; calls=2
        ap=a[prev] if prev>=0 else a[0]
        x=[math.sqrt(ap)*(v-math.sqrt(1-a[t])*q)/math.sqrt(a[t])+math.sqrt(1-ap)*q for v,q in zip(x,e)]
        total+=calls; trace.extend((t,prev,calls,x[0],x[-1]))
    return [total,*trace,*x]
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("sd_sampler.nex").resolve(); data,p=fixture()
    cases=[(n,expected(p,s)) for n,s in ((0,1),(4,2),(5,0))]
    assert all(sum(abs(a-b) for a,b in zip(cases[0][1][11:],c[1][11:]))>1e-6 for c in cases[1:])
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"sd-unet-fixture.safetensors").write_bytes(data)
        for mode,prefix in variants:
            for n,want in cases:
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==0,(mode,n,r.stderr,r.stdout[-1000:])
                lines=r.stdout.splitlines(); assert lines[-1]=="PASS SD latent trajectory"
                got=list(map(float,lines[:-1])); assert len(got)==len(want)==139
                for i,(a,b) in enumerate(zip(got,want)):
                    if i in (0,1,2,3,6,7,8): assert a==b,(mode,n,i,a,b)
                    else: assert math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-8),(mode,n,i,a,b)
            for n in (1,2,3):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS SD sampler: 417 independent values, CFG 0/1/2, unequal context lengths, three refusals")
if __name__=="__main__": main()
