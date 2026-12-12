#!/usr/bin/env python3
"""Original SD1.5 U-Net small-latent FP64 reference; test-only torch."""
import argparse,hashlib,json,math,pathlib,subprocess,sys,tempfile
from taesd_check import measured,ROOT
from sd15_spatial_check import digest,REV,SHA

def reference(path,case,initial=None,context=None,timestep=501,side=8):
    assert side in (8,16)
    import torch
    from torch.nn import functional as F
    from safetensors import safe_open
    torch.set_num_threads(1)
    dtype=torch.float64; trace=[]
    with safe_open(str(path),framework="pt",device="cpu") as p,torch.inference_mode():
        assert len(p.keys())==686
        seen=set()
        def w(n):
            seen.add(n); return p.get_tensor(n).to(dtype)
        def linear(x,n,bias=True): return F.linear(x,w(n+".weight"),w(n+".bias") if bias else None)
        def conv(x,n,stride=1):
            weight=w(n+".weight"); return F.conv2d(x,weight,w(n+".bias"),stride=stride,padding=weight.shape[-1]//2)
        def gn(x,n,eps=1e-5): return F.group_norm(x,32,w(n+".weight"),w(n+".bias"),eps)
        def ln(x,n): return F.layer_norm(x,(x.shape[-1],),w(n+".weight"),w(n+".bias"),1e-5)
        def mark(x):
            a=x.permute(0,2,3,1).reshape(-1) if x.ndim==4 else x.reshape(-1)
            trace.extend((a.numel(),a[0].item(),a[-1].item()))
        freqs=torch.exp(-math.log(10000)*torch.arange(160,dtype=dtype)/160)
        t=torch.cat((torch.cos(timestep*freqs),torch.sin(timestep*freqs)))[None]
        temb=linear(F.silu(linear(t,"time_embedding.linear_1")),"time_embedding.linear_2")
        mark(temb)
        ctx=torch.tensor([(i*11%61-30)/32 for i in range(3072)],dtype=dtype).reshape(4,768)
        if case: ctx.flatten()[22]+=1
        if context is not None:
            assert len(context)%768==0 and 1<=len(context)//768<=77
            ctx=torch.tensor(context,dtype=dtype).reshape(-1,768)
        def res(x,n):
            y=conv(F.silu(gn(x,n+".norm1")),n+".conv1")
            y=y+linear(F.silu(temb),n+".time_emb_proj")[:,:,None,None]
            y=conv(F.silu(gn(y,n+".norm2")),n+".conv2")
            if n+".conv_shortcut.weight" in p.keys(): x=conv(x,n+".conv_shortcut")
            return x+y
        def att(a,context,n):
            c=a.shape[-1]; hd=c//8
            q=linear(a,n+".to_q",False).reshape(-1,8,hd).transpose(0,1)
            k=linear(context,n+".to_k",False).reshape(-1,8,hd).transpose(0,1)
            v=linear(context,n+".to_v",False).reshape(-1,8,hd).transpose(0,1)
            out=(torch.softmax(q@k.transpose(-1,-2)/math.sqrt(hd),dim=-1)@v).transpose(0,1).reshape(-1,c)
            return linear(out,n+".to_out.0")
        def spatial(x,n):
            _,c,h,width=x.shape
            y=conv(gn(x,n+".norm",1e-6),n+".proj_in").reshape(c,h*width).T
            b=n+".transformer_blocks.0."
            u=ln(y,b+"norm1"); y=y+att(u,u,b+"attn1")
            y=y+att(ln(y,b+"norm2"),ctx,b+"attn2")
            value,gate=linear(ln(y,b+"norm3"),b+"ff.net.0.proj").chunk(2,dim=-1)
            y=y+linear(value*F.gelu(gate,approximate="none"),b+"ff.net.2")
            return x+conv(y.T.reshape(1,c,h,width),n+".proj_out")
        x=torch.tensor([(i*7%53-26)/32 for i in range(side*side*4)] if initial is None else initial,dtype=dtype).reshape(1,side,side,4).permute(0,3,1,2)
        y=conv(x,"conv_in"); mark(y); skips=[y]
        for level in range(4):
            b=f"down_blocks.{level}."
            for j in range(2):
                y=res(y,b+f"resnets.{j}")
                if level<3: y=spatial(y,b+f"attentions.{j}")
                skips.append(y); mark(y)
            if level<3: y=conv(y,b+"downsamplers.0.conv",2); skips.append(y); mark(y)
        y=res(y,"mid_block.resnets.0"); mark(y)
        y=spatial(y,"mid_block.attentions.0"); mark(y)
        y=res(y,"mid_block.resnets.1"); mark(y)
        for level in range(4):
            b=f"up_blocks.{level}."
            for j in range(3):
                y=res(torch.cat((y,skips.pop()),dim=1),b+f"resnets.{j}")
                if level>0: y=spatial(y,b+f"attentions.{j}")
                mark(y)
            if level<3: y=conv(F.interpolate(y,scale_factor=2,mode="nearest"),b+"upsamplers.0.conv"); mark(y)
        assert not skips
        y=conv(F.silu(gn(y,"conv_norm_out")),"conv_out"); mark(y)
        assert seen==set(p.keys()),sorted(set(p.keys())-seen)
        assert tuple(y.shape)==(1,4,side,side) and len(trace)==96
        return trace+y.permute(0,2,3,1).reshape(-1).tolist()

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights",type=pathlib.Path,required=True)
    ap.add_argument("--reference",type=int,choices=(0,1))
    ap.add_argument("--nex",type=pathlib.Path); ap.add_argument("--report",type=pathlib.Path)
    ap.add_argument("--cases",type=int,choices=(1,2),default=1)
    ap.add_argument("--timeout",type=int,default=3600)
    args=ap.parse_args(); path=args.weights.resolve()
    assert digest(path)==SHA,"checkpoint hash mismatch"
    if args.reference is not None: print(json.dumps(reference(path,args.reference))); return
    assert args.nex and args.report and not args.report.exists()
    exe=args.nex.resolve(); runs=[]; prev=None
    with tempfile.TemporaryDirectory(prefix="nex-sd15-unet-") as tmp:
        d=pathlib.Path(tmp); (d/"sd15-unet.safetensors").symlink_to(path)
        for case in range(args.cases):
            ref,refstats=measured([sys.executable,str(pathlib.Path(__file__).resolve()),"--weights",str(path),"--reference",str(case)],d,args.timeout)
            want=json.loads(ref)
            out,stats=measured([str(exe),"run",str(ROOT/"tests/image_external/sd15_unet.nex"),str(case)],d,args.timeout)
            lines=out.splitlines(); assert lines[-1]=="PASS SD15 full small-latent U-Net"
            got=list(map(float,lines[:-1])); assert len(got)==len(want)==352 and all(map(math.isfinite,got))
            for i,(a,b) in enumerate(zip(got,want)):
                if i<96 and i%3==0: assert a==b,(i,a,b)
                else: assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8),(i,a,b)
            err=[abs(a-b) for a,b in zip(got[96:],want[96:])]
            if prev is not None: assert sum(abs(a-b) for a,b in zip(prev,got[96:]))>1e-6
            prev=got[96:]
            runs.append(dict(stats,case=case,reference=refstats,stage_records=32,epsilon_values=256,max_abs_error=max(err),output_sha256=hashlib.sha256(out.encode()).hexdigest()))
    report=dict(schema="nex-sd15-unet/1",checkpoint_sha256=SHA,revision=REV,source_commit=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),binary_sha256=digest(exe),runs=runs,scope="complete original U-Net at 8x8 latent with four synthetic context tokens, one timestep per case, not image generation or full resolution")
    with args.report.open("x") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
