"""Restart between CFG branches, compare both model predictions and DDIM.
Synthetic checkpoint only; independent scalar oracle."""
import math,pathlib,statistics,sys,tempfile
from sd_unet_check import fixture,reference
from sd15_creator_resume import drive_guided
from sd15_journey_resume import hash_state
ROOT=pathlib.Path(__file__).resolve().parents[1]
def expected(p,scale,strength=0):
    x=[(i*7%31-15)/16 for i in range(128)]
    pos=[[(i*11%23-11)/16 for i in range(r*5,r*5+5)] for r in range(3)]
    neg=[[(i*3%17-8)/16 for i in range(r*5,r*5+5)] for r in range(2)]
    alphas=[]; a=1.; lo=math.sqrt(.00085); hi=math.sqrt(.012)
    for i in range(1000):
        a*=1-(lo+(hi-lo)*i/999)**2; alphas.append(a)
    records=[]
    for t,prev in ((501,1),(1,0)):
        u=reference(p,False,initial=x,timestep=t,context=neg)
        v=reference(p,False,initial=x,timestep=t,context=pos)
        e=[a+scale*(b-a) for a,b in zip(u[96:],v[96:])]
        if strength:
            sigma=statistics.pstdev(e); target=statistics.pstdev(v[96:])
            if sigma>1e-12: e=[(1-strength)*q+strength*(q/sigma)*target for q in e]
        at,ap=alphas[t],alphas[prev]
        x=[math.sqrt(ap)*(a-math.sqrt(1-at)*b)/math.sqrt(at)+math.sqrt(1-ap)*b for a,b in zip(x,e)]
        records.append((u,v,e,x))
    return records
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve(); data,p=fixture(); want=expected(p,7.5)
    assert sum(abs(a-b) for a,b in zip(want[0][0][96:],want[0][1][96:]))>1e-6
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp); work=d/"job"; work.mkdir(); cwd=d/"runtime"; cwd.mkdir()
        (cwd/"sd-unet-fixture.safetensors").write_bytes(data)
        (cwd/"fixture-job.json").write_text('{"side":8,"guidance":7.5}')
        prefix=[str(exe),"run",str(ROOT/"tests/sd_resume_step.nex")]
        identity=dict(schema="synthetic-cfg/1",steps=2,guidance=7.5)
        state=drive_guided(prefix,cwd,work,identity,2,128,15,10,8,600,4)
        assert state["step"]==0 and state["unet"] is None and state["negative_epsilon"] is not None
        digest=hash_state(state["negative_epsilon"])
        del state
        state=drive_guided(prefix,cwd,work,identity,2,128,15,10,8,600,1)
        assert state["unet"][0]==8 and hash_state(state["negative_epsilon"])==digest
        del state
        state=drive_guided(prefix,cwd,work,identity,2,128,15,10,8,600,4)
        assert state["step"]==1 and state["unet"] is None and state["negative_epsilon"] is None
        del state
        state=drive_guided(prefix,cwd,work,identity,2,128,15,10,8,600,0)
        assert state["step"]==2 and state["unet"] is None and state["negative_epsilon"] is None
        for h,(u,v,e,x) in zip(state["history"],want):
            assert h["negative_stage_trace"][::3]==u[:96:3] and h["stage_trace"][::3]==v[:96:3]
            for name,ref in (("negative_stage_trace",u[:96]),("stage_trace",v[:96]),("negative_epsilon",u[96:]),("positive_epsilon",v[96:]),("epsilon",e),("latent",x)):
                a=h[name]; assert len(a)==len(ref)
                assert all(math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-8) for a,b in zip(a,ref)),name
            for name in ("negative_epsilon","positive_epsilon","epsilon","latent"):
                assert h[name+"_sha256"]==hash_state(h[name])
        assert state["latent"]==state["history"][-1]["latent"]
        try: drive_guided(prefix,cwd,work,dict(identity,guidance=2),2,128,15,10,8,600,0)
        except AssertionError: pass
        else: raise AssertionError("changed guidance accepted")
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp); work=d/"job"; work.mkdir(); cwd=d/"runtime"; cwd.mkdir()
        (cwd/"sd-unet-fixture.safetensors").write_bytes(data)
        (cwd/"fixture-job.json").write_text('{"side":8,"guidance":7.5,"guidance_rescale":0.5}')
        prefix=[str(exe),"run",str(ROOT/"tests/sd_resume_step.nex")]
        identity=dict(schema="synthetic-cfg/1",steps=2,guidance=7.5,guidance_rescale=.5)
        state=drive_guided(prefix,cwd,work,identity,2,128,15,10,8,600,4)
        assert state["step"]==0 and state["negative_epsilon"] is not None
        before=hash_state(state)
        try: drive_guided(prefix,cwd,work,dict(identity,guidance_rescale=1),2,128,15,10,8,600,0)
        except AssertionError: pass
        else: raise AssertionError("changed rescale accepted")
        from sd15_journey_resume import load_state
        assert hash_state(load_state(work/"trajectory.json",identity))==before
        state=drive_guided(prefix,cwd,work,identity,2,128,15,10,8,600,0)
        assert state["step"]==2 and len(state["history"])==2
        adjusted=expected(p,7.5,.5)
        assert sum(abs(a-b) for a,b in zip(adjusted[-1][3],want[-1][3]))>1e-8
        for h,(u,v,e,x) in zip(state["history"],adjusted):
            for name,ref in (("negative_stage_trace",u[:96]),("stage_trace",v[:96]),("negative_epsilon",u[96:]),("positive_epsilon",v[96:]),("epsilon",e),("latent",x)):
                a=h[name]; assert len(a)==len(ref)
                assert all(math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-8) for a,b in zip(a,ref)),name
            for name in ("negative_epsilon","positive_epsilon","epsilon","latent"):
                assert h[name+"_sha256"]==hash_state(h[name])
    print("PASS resumed CFG: 384 stage fields, 512 branch epsilon, 256 guided epsilon and 256 latent values per strength; baseline and half-rescale branch recovery, changed-strength refusal")
if __name__=="__main__": main()
