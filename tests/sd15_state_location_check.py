"""Actual host persistence/lock tests; no neural model or external service."""
import pathlib,tempfile,subprocess,sys
from sd15_state_location import locked_job,atomic_bytes
from sd15_journey_resume import save_state,load_state,hash_state
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    with tempfile.TemporaryDirectory() as tmp:
        root=pathlib.Path(tmp); state=root/"durable"; state.mkdir()
        a=root/"executor-a"; a.mkdir(); b=root/"executor-b"; b.mkdir()
        identity=dict(schema="fixture",source_commit="test-only")
        payload=dict(step=1,latent=[.125,-.25],unet=None,history=[])
        with locked_job(a,state):
            save_state(state/"trajectory.json",identity,payload)
            assert not (a/"trajectory.json").exists()
            code="from sd15_state_location import locked_job; import sys;\nwith locked_job(sys.argv[1],sys.argv[2]): pass"
            for work,sd in ((b,state),(a,b)):
                p=subprocess.run([sys.executable,"-c",code,str(work),str(sd)],cwd=pathlib.Path(__file__).parent,capture_output=True,text=True)
                assert p.returncode!=0 and "BlockingIOError" in p.stderr,p.stderr
        import shutil
        shutil.rmtree(a)
        with locked_job(b,state):
            assert load_state(state/"trajectory.json",identity)==payload
            try: load_state(state/"trajectory.json",dict(identity,source_commit="other"))
            except AssertionError: pass
            else: raise AssertionError("foreign identity accepted")
            atomic_bytes(b/"render-report.json",b'{"status":"fixture"}')
            assert (b/"render-report.json").read_bytes()==b'{"status":"fixture"}'
            assert not list(b.glob(".commit-*"))
        (b/"trajectory.json").write_text("{}")
        try:
            with locked_job(b,state): pass
        except AssertionError: pass
        else: raise AssertionError("ambiguous local trajectory accepted")
    print("PASS durable Creator state: lost workspace recovery, two lock conflicts, identity and local collision refusals")
if __name__=="__main__": main()
