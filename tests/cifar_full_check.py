#!/usr/bin/env python3
"""Independent upstream Diffusers full-graph oracle for the pinned checkpoint."""
import argparse
import hashlib
import json
import math
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from cifar_stem_check import REV,SHA,BASE,digest
from taesd_check import ROOT,measured

def config():
    with urllib.request.urlopen(BASE+"config.json",timeout=90) as r:
        cfg=json.load(r)
    expected={"sample_size":32,"in_channels":3,"out_channels":3,
              "block_out_channels":[128,256,256,256],"layers_per_block":2,
              "down_block_types":["DownBlock2D","AttnDownBlock2D","DownBlock2D","DownBlock2D"],
              "up_block_types":["UpBlock2D","UpBlock2D","AttnUpBlock2D","UpBlock2D"],
              "downsample_padding":0,"attention_head_dim":None,"norm_eps":1e-6,
              "norm_num_groups":32,"mid_block_scale_factor":1,
              "center_input_sample":False,"act_fn":"silu","freq_shift":1,
              "flip_sin_to_cos":False,"time_embedding_type":"positional"}
    for k,v in expected.items(): assert cfg[k]==v,(k,cfg[k],v)
    return cfg

def model(path,cfg):
    import torch
    from diffusers import UNet2DModel
    from diffusers.models.attention_processor import Attention, AttnProcessor
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    m=UNet2DModel.from_config(cfg).double().eval()
    p=load_file(str(path),device="cpu")
    m._convert_deprecated_attention_blocks(p)
    m.load_state_dict(p,strict=True)
    # Classic attention rather than fused, platform-dependent SDPA.
    # UNet2DModel v0.30.3 has no model-level set_attn_processor method.
    # Configure the six actual Attention modules and assert their count.
    attention_count=0
    for module in m.modules():
        if isinstance(module,Attention):
            module.set_processor(AttnProcessor())
            module.upcast_softmax=False
            attention_count+=1
    assert attention_count==6,attention_count
    import types
    def project(self,timesteps):
        angles=timesteps.double()[:,None]*torch.exp(-math.log(10000)*torch.arange(64,dtype=torch.float64)/63)
        return torch.cat([angles.sin(),angles.cos()],dim=-1)
    m.time_proj.forward=types.MethodType(project,m.time_proj)
    return m

def reference(path,cfg,n):
    import torch
    m=model(path,cfg); trace=[]; hooks=[]
    def add(x):
        if x.ndim==4: x=x.permute(0,2,3,1)
        a=x.reshape(-1)
        trace.extend([a.numel(),a[0].item(),a[-1].item()])
    def register(module,down=False):
        hooks.append(module.register_forward_hook(lambda _,inp,out: add(out[0] if down else out)))
    register(m.time_embedding); register(m.conv_in)
    for block in m.down_blocks: register(block,True)
    register(m.mid_block)
    for block in m.up_blocks: register(block)
    register(m.conv_out)
    t=317 if n==8 else 731
    x=torch.tensor([((i*13+7)%41-20)/16 for i in range(n*n*3)],dtype=torch.float64).reshape(1,n,n,3).permute(0,3,1,2)
    with torch.inference_mode(): y=m(x,t).sample
    for hook in hooks: hook.remove()
    assert len(trace)==36 and tuple(y.shape)==(1,3,n,n)
    print(json.dumps(trace+y.permute(0,2,3,1).reshape(-1).tolist()))

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser()
    p.add_argument("--weights",type=pathlib.Path,required=True)
    p.add_argument("--config",type=pathlib.Path)
    p.add_argument("--reference",type=int,choices=(8,32))
    p.add_argument("--nex",type=pathlib.Path)
    p.add_argument("--report",type=pathlib.Path)
    a=p.parse_args(); path=a.weights.resolve()
    assert digest(path)==SHA
    if a.reference is not None:
        assert a.config
        reference(path,json.loads(a.config.read_text()),a.reference); return
    assert a.nex and a.nex.is_file() and a.report and not a.report.exists()
    exe=a.nex.resolve(); cfg=config()
    runs=[]
    with tempfile.TemporaryDirectory(prefix="nex-cifar-full-") as tmp:
        work=pathlib.Path(tmp); shutil.copyfile(path,work/"ddpm-cifar10.safetensors")
        config_path=work/"config.json"; config_path.write_text(json.dumps(cfg))
        source=ROOT/"tests"/"image_external"/"cifar_full.nex"
        for n,modes in ((8,("run","interpret")),(32,("run",))):
            ref,refstats=measured([sys.executable,str(pathlib.Path(__file__).resolve()),"--weights",str(path),"--config",str(config_path),"--reference",str(n)],work,1800)
            want=json.loads(ref); assert len(want)==36+n*n*3 and all(map(math.isfinite,want))
            for mode in modes:
                out,stats=measured([str(exe),mode,str(source),str(n)],work,1800)
                lines=out.splitlines(); assert lines[-1]=="PASS CIFAR10 full U-Net epsilon"
                got=list(map(float,lines[:-1]))
                assert len(got)==len(want) and all(map(math.isfinite,got))
                assert got[:36:3]==want[:36:3]
                diff=[x-y for x,y in zip(got,want)]
                assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,want)),(n,mode,max(map(abs,diff)))
                runs.append(dict(stats,size=n,mode=mode,reference=refstats,
                                 epsilon_values=n*n*3,trace_values=36,
                                 trace_max_abs_error=max(map(abs,diff[:36])),
                                 max_abs_error=max(map(abs,diff[36:])),
                                 rmse=math.sqrt(math.fsum(d*d for d in diff[36:])/(n*n*3))))
    report={"schema":"nex-cifar-full/1","source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),"checkpoint_revision":REV,"checkpoint_sha256":SHA,
            "nex_binary_sha256":digest(exe),"platform":platform.platform(),"machine":platform.machine(),"runs":runs,
            "reference":"Diffusers 0.30.3 UNet2DModel, strict original weights, classic attention, sinusoid and softmax kept in FP64",
            "scope":"complete epsilon predictor, 8x8 and original 32x32 inputs; no generation or native VM throughput claim"}
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
