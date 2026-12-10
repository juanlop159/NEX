"""Original SD1.5 FP16 spatial transformer block oracle, test-only torch."""
import argparse,hashlib,json,math,pathlib,subprocess,sys,tempfile
from taesd_check import measured,ROOT
REV="f03de327dd89b501a01da37fc5240cf4fdba85a1"
SHA="c83908253f9a64d08c25fc90874c9c8aef9a329ce1ca5fb909d73b0c83d1ea21"
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
def reference(path,case):
    import torch
    from torch.nn import functional as F
    from safetensors import safe_open
    torch.set_num_threads(1)
    with safe_open(str(path),framework="pt",device="cpu") as p,torch.inference_mode():
        prefix="down_blocks.0.attentions.0."
        def w(n): return p.get_tensor(prefix+n).to(torch.float64)
        def linear(x,n,bias=True): return F.linear(x,w(n+".weight"),w(n+".bias") if bias else None)
        x=torch.tensor([(i*7%53-26)/32 for i in range(1280)],dtype=torch.float64).reshape(4,320)
        ctx=torch.tensor([(i*11%61-30)/32 for i in range(2304)],dtype=torch.float64).reshape(3,768)
        if case: ctx.flatten()[22]+=1
        a=F.group_norm(x.T.reshape(1,320,2,2),32,w("norm.weight"),w("norm.bias"),1e-6)
        a=F.conv2d(a,w("proj_in.weight"),w("proj_in.bias")).reshape(320,4).T
        b="transformer_blocks.0."
        def norm(a,n): return F.layer_norm(a,(320,),w(b+n+".weight"),w(b+n+".bias"),1e-5)
        def att(a,ctx,n):
            n=b+n
            q=linear(a,n+".to_q",False).reshape(-1,8,40).transpose(0,1)
            k=linear(ctx,n+".to_k",False).reshape(-1,8,40).transpose(0,1)
            v=linear(ctx,n+".to_v",False).reshape(-1,8,40).transpose(0,1)
            y=(torch.softmax(q@k.transpose(-1,-2)/math.sqrt(40),dim=-1)@v).transpose(0,1).reshape(-1,320)
            return linear(y,n+".to_out.0")
        u=norm(a,"norm1"); a=a+att(u,u,"attn1")
        a=a+att(norm(a,"norm2"),ctx,"attn2")
        val,gate=linear(norm(a,"norm3"),b+"ff.net.0.proj").chunk(2,dim=-1)
        a=a+linear(val*F.gelu(gate,approximate="none"),b+"ff.net.2")
        a=F.conv2d(a.T.reshape(1,320,2,2),w("proj_out.weight"),w("proj_out.bias")).reshape(320,4).T
        return (x+a).reshape(-1).tolist()
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights",type=pathlib.Path,required=True); ap.add_argument("--nex",type=pathlib.Path,required=True)
    ap.add_argument("--report",type=pathlib.Path,required=True); ap.add_argument("--timeout",type=int,default=1800)
    args=ap.parse_args(); path=args.weights.resolve(); exe=args.nex.resolve()
    assert digest(path)==SHA,"checkpoint hash mismatch"; assert not args.report.exists()
    runs=[]; prev=None
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp); (d/"sd15-unet.safetensors").symlink_to(path)
        for case in (0,1):
            want=reference(path,case)
            out,stats=measured([str(exe),"run",str(ROOT/"tests/image_external/sd15_spatial.nex"),str(case)],d,args.timeout)
            lines=out.splitlines(); assert lines[-1]=="PASS SD15 original spatial transformer"
            got=list(map(float,lines[:-1])); assert len(got)==len(want)==1280
            err=[a-b for a,b in zip(got,want)]
            assert all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8) for a,b in zip(got,want)),max(map(abs,err))
            if prev is not None: assert sum(abs(a-b) for a,b in zip(prev,got))>1e-6
            prev=got
            runs.append(dict(stats,case=case,activations=1280,max_abs_error=max(map(abs,err))))
    report=dict(schema="nex-sd15-spatial/1",checkpoint_sha256=SHA,revision=REV,source_commit=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),binary_sha256=digest(exe),runs=runs,scope="one 2x2 spatial transformer, synthetic features and context, original weights; not full UNet")
    with args.report.open("x") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
