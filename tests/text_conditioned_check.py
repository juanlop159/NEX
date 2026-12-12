"""Independent synthetic prompt-to-latent and RGB differential test."""
import math
import pathlib
import subprocess
import sys
import tempfile
import generative_check as flow
import text_encoder_check as text
from nexvm_native import png_pixels

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("text_conditioned.nex").resolve()
    data,p=flow.fixture(context_dim=4); weights,q=text.fixture()
    def context(ids):
        _,a=text.reference(q,ids); return [a[i:i+4] for i in range(0,len(a),4)]
    empty=context([97])
    ctx_a=context([256,257]); ctx_b=context([256,98])
    # Guard against a degenerate test stimulus: periodic synthetic embedding
    # rows 256 and 257 differ only by a constant removed by LayerNorm.
    assert max(abs(x-y) for row_a,row_b in zip(ctx_a,ctx_b) for x,y in zip(row_a,row_b))>1e-6
    a=flow.reference(p,ctx_a,empty)
    b=flow.reference(p,ctx_b,empty)
    assert sum(abs(x-y) for x,y in zip(a,b))>1e-9
    # Negative control: identical contexts must not change the prediction.
    assert a==flow.reference(p,ctx_a,empty)
    frames=[flow.rgb_reference(a,p),flow.rgb_reference(b,p)]
    with tempfile.TemporaryDirectory() as tmp:
        work=pathlib.Path(tmp)
        (work/"flow-text.safetensors").write_bytes(data)
        (work/"text-fixture.safetensors").write_bytes(weights)
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS text-conditioned reference pipeline"
            got=list(map(float,lines[:-1])); want=a+b
            assert len(got)==32 and all(math.isclose(u,v,abs_tol=1e-9,rel_tol=1e-8) for u,v in zip(got,want)),(mode,got,want)
            for i,key in enumerate(("a","b")):
                for j in range(2):
                    assert png_pixels((work/f"text-{key}{j}.png").read_bytes())==(8,2,frames[i][j]),(mode,key,j)
            for n in (1,2):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS byte text -> causal context -> Heun latent -> RGB: 32 activations, 192 exact RGB channels, two refusals")
if __name__=="__main__": main()
