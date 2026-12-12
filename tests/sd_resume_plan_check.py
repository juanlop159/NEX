"""Independent topology/trajectory ledger, no model file access."""
import json,pathlib,subprocess,sys,tempfile
from sd_plan_check import reference
ROOT=pathlib.Path(__file__).resolve().parents[1]
def states(n):
    h,c=n,4; skips=[]; out=[]
    def record():
        done=len(out)+1
        out.append(3+h*h*c+1280+sum(v for v,_ in skips)+len(skips)+3*done)
    record()
    c=320; skips.append((h*h*c,c)); record()
    widths=(320,640,1280,1280)
    for level,co in enumerate(widths):
        for _ in range(2):
            c=co; skips.append((h*h*c,c)); record()
        if level<3:
            h//=2; skips.append((h*h*c,c)); record()
    for _ in range(3): record()
    for level,co in enumerate(reversed(widths)):
        for _ in range(3):
            v,sc=skips.pop(); assert v==h*h*sc
            c=co; record()
        if level<3:
            h*=2; record()
    c=4; record()
    assert len(out)==32 and not skips and h==n
    return out
def expected(n,np,nn,steps,scale,segment):
    branches=1 if scale==1 else 2
    latent=n*n*4; ctx=768*(np+(nn if branches==2 else 0))
    history=1+branches*96+(2 if branches==1 else 4)*latent
    cuts=[min(i,32) for i in range(segment,32+segment,segment)]
    peak=max(states(n)[i-1] for i in cuts)
    extra=latent+96 if branches==2 else 0
    whole=max(1+2*latent+ctx+steps*history,1+2*latent+ctx+(steps-1)*history+peak+extra)
    work=reference(n,np)[1]+(reference(n,nn)[1] if branches==2 else 0)
    return dict(schema="nex-sd-resume-plan/1",prediction_calls=steps*branches,
        committed_segments=steps*(branches*len(cuts)+1),max_stage_numeric_values=peak,
        max_trajectory_numeric_values=whole,context_numeric_values=ctx,
        final_history_numeric_values=steps*history,baseline_unet_mac_upper=steps*work,
        current_snapshot_byte_cap=16777216)
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        def run(args):
            return subprocess.run([str(exe),"run",str(ROOT/"tools/creator_sd15_resume_plan.nex"),*map(str,args)],
                                  cwd=tmp,capture_output=True,text=True,timeout=300)
        for n in (8,16):
            for scale in (1,7.5):
                for segment in (1,3,8):
                    args=(n,77,2,16,scale,segment)
                    r=run(args); assert r.returncode==0,r.stderr
                    assert json.loads(r.stdout)==expected(*args),(args,r.stdout,expected(*args))
        for args in ((32,77,2,16,1,1),(8,78,2,16,1,1),(8,77,2,1,1,1),(8,77,2,16,0,1),(8,77,2,16,1,9)):
            r=run(args); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,r.stderr
        assert not list(pathlib.Path(tmp).iterdir())
    print("PASS Creator resume plan: 12 independent ledgers, five refusals, no model I/O")
if __name__=="__main__": main()
