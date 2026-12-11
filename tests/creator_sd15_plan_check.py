"""Hosted resource inspection JSON and no checkpoint access."""
import json,pathlib,subprocess,sys,tempfile
from sd_plan_check import reference
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        for n in (8,16,32,64):
            for nk in (4,77):
                r=subprocess.run([str(exe),"run",str(ROOT/"tools/creator_sd15_plan.nex"),str(n),str(nk)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==0,r.stderr
                m=json.loads(r.stdout); want=reference(n,nk)
                assert m["schema"]=="nex-sd-plan/1" and m["latent_side"]==n and m["context_tokens"]==nk
                keys=("current_shape_allowed","mac_upper","logical_kernel_elements","max_activation_elements","max_retained_skip_elements","guard_violations","mac_ops")
                assert [m[k] for k in keys]==want[:7]
                assert len(m["stages"])==32 and [v for row in m["stages"] for v in row]==want[7:]
        for n,nk in ((24,77),(8,78)):
            r=subprocess.run([str(exe),"run",str(ROOT/"tools/creator_sd15_plan.nex"),str(n),str(nk)],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==1 and not r.stdout and "assert" in r.stderr
        assert not list(pathlib.Path(tmp).iterdir())
    print("PASS Creator SD resource inspection: eight JSON ledgers, two refusals, no model files")
if __name__=="__main__": main()
