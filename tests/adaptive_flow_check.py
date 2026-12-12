"""Adaptive checkpoint-backed flow vs independent Fraction-grid controller."""
import math
import pathlib
import subprocess
import sys
import tempfile
from generative_check import fixture,reference

CONTROL=(1e-5,1e-4,0,12,512)

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    source=pathlib.Path(__file__).with_name("adaptive_flow.nex").resolve()
    data,p=fixture(); x,trace,stats=reference(p,adaptive=CONTROL)
    assert stats[1]>0 and stats[2]==2*stats[0]+stats[1] and len(trace)==4*(stats[0]+stats[1])
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"generative-fixture.safetensors").write_bytes(data)
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(source),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS adaptive flow"
            got=list(map(float,lines[:-1]))
            assert got[:4]==stats+[len(trace)//4],(mode,got[:4],stats)
            actual=got[4:-16]; assert len(actual)==len(trace)
            for i,(a,b) in enumerate(zip(actual,trace)):
                if i%4==2: assert math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-8),(mode,i,a,b)
                else: assert a==b,(mode,i,a,b)
            assert all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8) for a,b in zip(got[-16:],x)),(mode,got[-16:],x)
            for n in range(1,7):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print(f"PASS adaptive flow: {stats[0]} accepted, {stats[1]} rejected, {stats[2]} guided evaluations, 16 independent latents and six refusals")
if __name__=="__main__": main()
