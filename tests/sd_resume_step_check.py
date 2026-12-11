"""Hosted synthetic trajectory across fresh processes, same scheduler and graph."""
import math,pathlib,sys,tempfile
from sd_unet_check import fixture
from sd_sampler_check import expected
from sd15_creator_resume import drive
from sd15_journey_resume import hash_state
from sd15_state_location import locked_job
import shutil
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve(); data,p=fixture(); want=expected(p,1)[11:]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp); work=d/"job"; work.mkdir(); cwd=d/"runtime"; cwd.mkdir()
        (cwd/"sd-unet-fixture.safetensors").write_bytes(data)
        (cwd/"fixture-job.json").write_text('{"side":8}')
        prefix=[str(exe),"run",str(ROOT/"tests/sd_resume_step.nex")]
        identity=dict(schema="synthetic-resume/1",steps=2)
        durable=d/"durable"; durable.mkdir()
        # Commit a segment, destroy the disposable workspace, then resume.
        with locked_job(work,durable):
            state=drive(prefix,cwd,work,identity,2,128,15,8,300,1,state_dir=durable)
        assert state["step"]==0 and state["unet"][0]==8
        del state
        assert (durable/"trajectory.json").exists() and not (work/"trajectory.json").exists()
        shutil.rmtree(work); work=d/"second-executor"; work.mkdir()
        with locked_job(work,durable):
            state=drive(prefix,cwd,work,identity,2,128,15,8,300,4,state_dir=durable)
        assert state["step"]==1 and state["unet"] is None
        del state
        with locked_job(work,durable):
            state=drive(prefix,cwd,work,identity,2,128,15,8,300,0,state_dir=durable)
        assert state["step"]==2 and state["unet"] is None
        assert len(state["initial_latent"])==128
        assert len(state["history"])==2 and all(len(h["stage_trace"])==96 and len(h["epsilon"])==len(h["latent"])==128 for h in state["history"])
        assert all(h["epsilon_sha256"]==hash_state(h["epsilon"]) and h["latent_sha256"]==hash_state(h["latent"]) for h in state["history"])
        assert state["history"][-1]["latent_sha256"]==hash_state(state["latent"])
        assert len(state["latent"])==len(want)==128
        assert all(math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-8) for a,b in zip(state["latent"],want))
        # A different job identity cannot consume the persisted trajectory.
        try: drive(prefix,cwd,work,dict(schema="other"),2,128,15,8,300,0,state_dir=durable)
        except AssertionError: pass
        else: raise AssertionError("different job accepted")
    print("PASS resumed SD trajectory: two DDIM steps, 128 independent latent values, cross-process job isolation")
if __name__=="__main__": main()
