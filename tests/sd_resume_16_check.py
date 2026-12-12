"""16-side reduced-width restartable trajectory vs independent scalar model.
No original-weight resolution claim; same hosted process harness as 8-side."""
import math,pathlib,sys,tempfile
from sd_unet_check import fixture,reference
from sd15_creator_resume import drive
from sd15_journey_resume import hash_state
ROOT=pathlib.Path(__file__).resolve().parents[1]
def reference_trajectory(p,side):
    x=[(i*7%31-15)/16 for i in range(side*side*2)]
    ctx=[[(i*11%23-11)/16 for i in range(r*5,r*5+5)] for r in range(3)]
    alphas=[]; a=1.; lo=math.sqrt(.00085); hi=math.sqrt(.012)
    for i in range(1000):
        a*=1-(lo+(hi-lo)*i/999)**2; alphas.append(a)
    records=[]
    for t,prev in ((501,1),(1,0)):
        result=reference(p,False,initial=x,timestep=t,context=ctx,side=side)
        e=result[96:]; at,ap=alphas[t],alphas[prev]
        x=[math.sqrt(ap)*(v-math.sqrt(1-at)*q)/math.sqrt(at)+math.sqrt(1-ap)*q for v,q in zip(x,e)]
        records.append((result[:96],e,x))
    return records
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve(); data,p=fixture(); want=reference_trajectory(p,16)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp); work=d/"job"; work.mkdir(); cwd=d/"runtime"; cwd.mkdir()
        (cwd/"sd-unet-fixture.safetensors").write_bytes(data)
        (cwd/"fixture-job.json").write_text('{"side":16}')
        prefix=[str(exe),"run",str(ROOT/"tests/sd_resume_step.nex")]
        identity=dict(schema="synthetic-resume/16",steps=2,latent_side=16)
        state=drive(prefix,cwd,work,identity,2,512,15,8,600,5)
        assert state["step"]==1 and state["unet"] is None
        del state
        state=drive(prefix,cwd,work,identity,2,512,15,8,600,0)
        assert state["step"]==2 and state["unet"] is None
        for h,(trace,e,x) in zip(state["history"],want):
            assert h["epsilon_sha256"]==hash_state(h["epsilon"])
            assert h["latent_sha256"]==hash_state(h["latent"])
            assert h["stage_trace"][::3]==trace[::3]
            for a,b in ((h["stage_trace"],trace),(h["epsilon"],e),(h["latent"],x)):
                assert len(a)==len(b)
                assert all(math.isclose(v,w,abs_tol=1e-8,rel_tol=1e-8) for v,w in zip(a,b))
        assert len(state["latent"])==512 and state["latent"]==state["history"][-1]["latent"]
    print("PASS resumed 16-side SD trajectory: 192 trace fields, 1024 epsilon and 1024 latent values")
if __name__=="__main__": main()
