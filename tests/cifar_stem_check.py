#!/usr/bin/env python3
"""Original DDPM-CIFAR10 weights, partial U-Net differential gate."""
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
from taesd_check import ROOT, measured
REV="267b167dc01f0e4e61923ea244e8b988f84deb80"
SHA="1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f"
BASE=f"https://huggingface.co/google/ddpm-cifar10-32/resolve/{REV}/"

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""): h.update(block)
    return h.hexdigest()

def reference(path):
    import torch
    from torch.nn import functional as F
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    p=load_file(str(path),device="cpu")
    def w(name): return p[name].to(torch.float64)
    def conv(x,name): return F.conv2d(x,w(name+".weight"),w(name+".bias"),padding=1)
    def lin(x,name): return F.linear(x,w(name+".weight"),w(name+".bias"))
    def norm(x,name): return F.group_norm(x,32,w(name+".weight"),w(name+".bias"),1e-6)
    def hwc(x): return x.permute(0,2,3,1).reshape(-1).tolist()
    with torch.inference_mode():
        angles=317*torch.exp(-math.log(10000)*torch.arange(64,dtype=torch.float64)/63)
        t=lin(F.silu(lin(torch.cat([angles.sin(),angles.cos()]),"time_embedding.linear_1")),"time_embedding.linear_2")
        x=torch.tensor([((i*13+7)%41-20)/16 for i in range(192)],dtype=torch.float64).reshape(1,8,8,3).permute(0,3,1,2)
        stem=conv(x,"conv_in"); pre="down_blocks.0.resnets.0"
        y=conv(F.silu(norm(stem,pre+".norm1")),pre+".conv1")
        y+=lin(F.silu(t),pre+".time_emb_proj").reshape(1,128,1,1)
        y=stem+conv(F.silu(norm(y,pre+".norm2")),pre+".conv2")
    print(json.dumps(t.tolist()+hwc(stem)+hwc(y)))

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser()
    p.add_argument("--weights",type=pathlib.Path,required=True)
    p.add_argument("--download",action="store_true")
    p.add_argument("--reference",action="store_true")
    p.add_argument("--nex",type=pathlib.Path)
    p.add_argument("--report",type=pathlib.Path)
    a=p.parse_args(); path=a.weights.resolve()
    if a.download and not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
            name=pathlib.Path(tmp.name)
            try:
                with urllib.request.urlopen(BASE+"diffusion_pytorch_model.safetensors",timeout=180) as r:
                    shutil.copyfileobj(r,tmp)
                tmp.flush(); assert digest(name)==SHA,"checkpoint SHA mismatch"
            except BaseException:
                name.unlink(missing_ok=True); raise
        name.replace(path)
    assert digest(path)==SHA
    if a.reference: reference(path); return
    assert a.nex and a.nex.is_file() and a.report and not a.report.exists()
    # Confirm actual pinned config, rather than assuming modern defaults.
    with urllib.request.urlopen(BASE+"config.json",timeout=90) as r: cfg=json.load(r)
    with urllib.request.urlopen(BASE+"scheduler_config.json",timeout=90) as r: sched=json.load(r)
    for k,v in {"sample_size":32,"in_channels":3,"out_channels":3,
                "block_out_channels":[128,256,256,256],"norm_num_groups":32,
                "norm_eps":1e-6,"act_fn":"silu","freq_shift":1,"flip_sin_to_cos":False}.items():
        assert cfg[k]==v,(k,cfg[k],v)
    assert sched["beta_schedule"]=="linear" and sched["beta_start"]==0.0001 and sched["beta_end"]==0.02
    assert sched.get("num_train_timesteps",sched.get("timesteps"))==1000 and sched["variance_type"]=="fixed_large"
    exe=a.nex.resolve()
    with tempfile.TemporaryDirectory(prefix="nex-cifar-stem-") as tmp:
        work=pathlib.Path(tmp); shutil.copyfile(path,work/"ddpm-cifar10.safetensors")
        ref,refstats=measured([sys.executable,str(pathlib.Path(__file__).resolve()),"--weights",str(path),"--reference"],work,1800)
        want=json.loads(ref); assert len(want)==16896 and all(map(math.isfinite,want))
        runs=[]
        for mode in ("run","interpret"):
            out,stats=measured([str(exe),mode,str(ROOT/"tests"/"image_external"/"cifar_stem.nex")],work,1800)
            lines=out.splitlines(); assert lines[-1]=="PASS CIFAR10 U-Net first stages"
            got=list(map(float,lines[:-1])); assert len(got)==len(want) and all(map(math.isfinite,got))
            diff=[x-y for x,y in zip(got,want)]
            assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,want)),(mode,max(map(abs,diff)))
            layers={}
            for key,start,end in (("time",0,512),("stem",512,8704),("residual",8704,16896)):
                layers[key]={"activations":end-start,"max_abs_error":max(map(abs,diff[start:end]))}
            runs.append(dict(stats,mode=mode,max_abs_error=max(map(abs,diff)),layers=layers))
    report={"schema":"nex-cifar-stem/1","source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
            "checkpoint_revision":REV,"checkpoint_sha256":SHA,"platform":platform.platform(),"machine":platform.machine(),
            "nex_binary_sha256":digest(exe),"input_shape_hwc":[8,8,3],"timestep":317,"reference":refstats,"runs":runs,
            "scope":"partial original U-Net graph: time embedding, input conv, first same-width residual on 8x8 fixture; not full epsilon prediction or generated image"}
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
