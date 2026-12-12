"""Exact compact stage exchange; persisted canonical state is unchanged."""
import json,pathlib,subprocess,sys,tempfile
from sd15_journey_resume import canonical,compact_stage_input,decode_snapshot,segment,hash_state
from sd_unet_check import fixture
ROOT=pathlib.Path(__file__).resolve().parents[1]

def refused(fn):
    try: fn()
    except (AssertionError,StopIteration,ValueError): return
    raise AssertionError("invalid snapshot accepted")

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve(); data,_=fixture()
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp); work=d/"work"; work.mkdir()
        (d/"sd-unet-fixture.safetensors").write_bytes(data)
        (d/"fixture-job.json").write_text('{"side":8}')
        # Same synthetic input as standalone journey, timestep 21 there.
        # The resume-step route uses t=501; compare its v2 state against
        # its own canonical v1 restoration, not different timesteps.
        x=[(i*7%31-15)/16 for i in range(128)]
        ctx=[(i*11%23-11)/16 for i in range(15)]
        (d/"latent.json").write_bytes(canonical(x)); (d/"context.json").write_bytes(canonical(ctx))
        prefix=[str(exe),"run",str(ROOT/"tests/sd_resume_step.nex"),"1","0","2"]
        full_prefix=[*prefix[:-3],"7","0","2"]
        state=None; saved=0; wire_saved=0
        for target in (2,3,5,8,13,14,18,32):
            full,stats=segment(full_prefix,d,target,state,work,300)
            compact,stats2=segment(prefix,d,target,state,work,300,compact=True)
            assert canonical(full)==canonical(compact) and hash_state(full)==hash_state(compact)
            wire_saved+=stats["snapshot_wire_bytes"]-stats2["snapshot_wire_bytes"]
            if state is not None and 2<=state[0]<=13:
                raw=compact_stage_input(state); saved+=len(canonical(state))-len(raw)
                assert json.loads(raw)[8]=="last-skip-alias/1"
            if 2<=target<=13:
                log=(work/stats2["log"]).read_text()
                assert log.startswith("NEX-SD-STATE/2\n")
                refused(lambda:decode_snapshot(log.replace("NEX-SD-STATE/2","NEX-SD-STATE/1")))
                lines=log.splitlines()
                # Locate the length sentinel structurally, not by searching
                # for the text "-1", which could be a legitimate activation.
                i=4
                for _ in range(2): i+=1+int(lines[i])
                count=int(lines[i]); i+=1
                for _ in range(count-1): i+=1+int(lines[i])
                assert lines[i]=="-1"
                lines[i]="0"; refused(lambda:decode_snapshot("\n".join(lines)+"\n"))
                assert stats["snapshot_wire_bytes"]>stats2["snapshot_wire_bytes"]
            state=compact
        assert saved>0 and wire_saved>0 and state[0]==32
        # Compare to a single full segment, no intermediate restoration.
        baseline,_=segment(full_prefix,d,32,None,work,300)
        assert canonical(state)==canonical(baseline)
        # A differing skip must not be compacted; preserve signed zero too.
        synthetic=[2,8,1,[0.0],[],[[-0.0]],[1],[1,0,0]]
        assert compact_stage_input(synthetic)==canonical(synthetic)
        # Invalid v2 marker outside a down-stage state is refused by NEX.
        bad=list(state); bad.append("last-skip-alias/1")
        (d/"unet-state.json").write_bytes(canonical(bad))
        r=subprocess.run([*prefix,"32","1"],cwd=d,capture_output=True,text=True,timeout=300)
        assert r.returncode==1 and not r.stdout and "assert" in r.stderr
    print(f"PASS compact stage exchange: eight exact cuts, canonical parity, {saved} synthetic input bytes and {wire_saved} output bytes elided")
if __name__=="__main__": main()
