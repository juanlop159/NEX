"""Execute fixed vs NEX-planned cuts, including unequal-context CFG.
Reduced-width synthetic model; planner costs use original SD widths,
so this is schedule invariance, not a real-shape MAC/RSS benchmark."""
import pathlib,sys,tempfile
from sd_unet_check import fixture
from sd15_creator_resume import drive,drive_guided
from sd15_adaptive_cuts import AdaptiveCuts
from sd15_journey_resume import canonical,hash_state
ROOT=pathlib.Path(__file__).resolve().parents[1]

def numerical(state):
    # Log names are execution-specific. Preserve all numeric arrays,
    # traces and hashes; exclude only the update log filename.
    return dict(state,history=[{k:v for k,v in h.items() if k!="update_log"} for h in state["history"]])

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve(); data,_=fixture()
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for guidance in (1,7.5):
            results=[]
            for adaptive in (False,True):
                work=d/f"job-{guidance}-{adaptive}"; work.mkdir()
                cwd=work/"runtime"; cwd.mkdir()
                (cwd/"sd-unet-fixture.safetensors").write_bytes(data)
                (cwd/"fixture-job.json").write_text(f'{{"side":8,"guidance":{guidance}}}')
                prefix=[str(exe),"run",str(ROOT/"tests/sd_resume_step.nex")]
                identity=dict(schema="synthetic-cut-invariance/1",steps=2,guidance=guidance)
                # Original SD costs select the cuts. Only the synthetic
                # fixture's context width differs. No user-facing CLI change.
                cuts=AdaptiveCuts(exe,ROOT,8,5,100000000000,4194304,300) if adaptive else None
                if guidance==1:
                    def run(limit):
                        return drive(prefix,cwd,work,identity,2,128,15,5,600,limit,cuts=cuts,context_width=5)
                else:
                    def run(limit):
                        return drive_guided(prefix,cwd,work,identity,2,128,15,10,5,600,limit,cuts=cuts,context_width=5)
                state=run(1); assert state["step"]==0 and state["unet"] is not None
                del state
                state=run(0); assert state["step"]==2 and state["unet"] is None
                results.append(numerical(state))
            assert canonical(results[0])==canonical(results[1]),guidance
            print(f"guidance={guidance} exact payload SHA-256 {hash_state(results[0])}")
    print("PASS adaptive neural cut invariance: two steps each single/dual context, exact arrays and traces")
if __name__=="__main__": main()
