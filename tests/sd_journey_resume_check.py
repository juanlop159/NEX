"""Fresh-process restart with exact state recovery, independent synthetic oracle."""
import math,pathlib,subprocess,sys,tempfile
from sd_unet_check import fixture,reference
from sd15_journey_resume import segment,save_state,load_state,hash_state
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve(); data,p=fixture(); want=reference(p,False)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp); work=d/"persist"; work.mkdir(); cwd=d/"runtime"; cwd.mkdir()
        (cwd/"sd-unet-fixture.safetensors").write_bytes(data)
        prefix=[str(exe),"run",str(ROOT/"tests/sd_journey_snapshot.nex")]
        identity=dict(case="synthetic",fixture="sd-unet/1"); checkpoint=work/"resume.json"
        continuous,_=segment(prefix,cwd,32,None,work,300)
        state=None
        for target in (1,13,18,32):
            state,_=segment(prefix,cwd,target,state,work,300)
            save_state(checkpoint,identity,state); old=hash_state(state)
            del state
            state=load_state(checkpoint,identity); assert hash_state(state)==old
        assert state==continuous,"fresh-process state differs"
        got=state[7]+state[3]; assert len(got)==len(want)==224
        assert all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8) for a,b in zip(got,want))
        try: load_state(checkpoint,dict(case="other"))
        except AssertionError: pass
        else: raise AssertionError("wrong job accepted")
        (cwd/"unet-state.json").write_text("[32,8,4,[],[],[],[],[]]")
        r=subprocess.run([*prefix,"32","1"],cwd=cwd,capture_output=True,text=True,timeout=300)
        assert r.returncode==1 and not r.stdout and "assert" in r.stderr
    print("PASS SD snapshot: exact fresh-process resume at four cuts, 224 independent values, two refusals")
if __name__=="__main__": main()
