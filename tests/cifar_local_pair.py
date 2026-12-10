#!/usr/bin/env python3
"""Paired real-weight local recomputation with independent FP64 gate."""
import argparse
import json
import math
import pathlib
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import urllib.request
from cifar_stem_check import BASE,SHA,REV,digest
from taesd_check import ROOT,measured

def reference(path):
    import torch
    from torch.nn import functional as F
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    p=load_file(str(path),device="cpu"); name="down_blocks.0.resnets.0.conv1"
    a=torch.tensor([((i*13+7)%41-20)/16 for i in range(32*32*128)],dtype=torch.float64).reshape(1,32,32,128)
    b=a.clone(); b[0,3,5,17]+=.5
    with torch.inference_mode():
        w=p[name+".weight"][:64].double(); bias=p[name+".bias"][:64].double()
        old=F.conv2d(a.permute(0,3,1,2),w,bias,padding=1)
        new=F.conv2d(b.permute(0,3,1,2),w,bias,padding=1)
    # No actual change can escape the conservative 16x16 tile region.
    assert torch.equal(old[:,:,16:,:],new[:,:,16:,:]) and torch.equal(old[:,:,:,16:],new[:,:,:,16:])
    print(json.dumps(new[:,:,:16,:16].permute(0,2,3,1).reshape(-1).tolist()))

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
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
    exe=a.nex.resolve(); src=ROOT/"tests"/"image_external"/"cifar_local_pair.nex"
    with tempfile.TemporaryDirectory(prefix="nex-cifar-local-") as tmp:
        work=pathlib.Path(tmp); shutil.copyfile(path,work/"ddpm-cifar10.safetensors")
        raw,refstats=measured([sys.executable,str(pathlib.Path(__file__).resolve()),"--weights",str(path),"--reference"],work,900)
        want=json.loads(raw); assert len(want)==16384 and all(map(math.isfinite,want))
        prior=None
        def run(policy):
            nonlocal prior
            out,stats=measured([str(exe),"run",str(src),"0" if policy=="dense" else "1"],work,900)
            lines=out.splitlines(); assert lines[-1]=="PASS real-weight local convolution"
            sec,pos=map(float,lines[:2]); got=list(map(float,lines[2:-1]))
            assert math.isfinite(sec) and sec>=0 and pos==(1024 if policy=="dense" else 256)
            assert len(got)==len(want) and all(map(math.isfinite,got))
            if prior is None: prior=got
            else: assert got==prior,"dense/local mismatch"
            assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,want))
            return dict(stats,operator_seconds=sec,positions=int(pos),max_abs_error=max(abs(x-y) for x,y in zip(got,want)))
        warmup=[run("dense"),run("local")]; pairs=[]
        for i in range(3):
            order=("dense","local") if i%2==0 else ("local","dense")
            runs={k:run(k) for k in order}
            d,l=runs["dense"],runs["local"]
            pairs.append(dict(order=order,runs=runs,process_speedup=d["wall_seconds"]/l["wall_seconds"],
                              operator_speedup=d["operator_seconds"]/l["operator_seconds"] if l["operator_seconds"]>0 else None))
    op=[p["operator_speedup"] for p in pairs]
    report={"schema":"nex-cifar-local-paired/1","source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
            "checkpoint_revision":REV,"checkpoint_sha256":SHA,"nex_binary_sha256":digest(exe),
            "platform":platform.platform(),"machine":platform.machine(),"reference":refstats,
            "exact_dense_local":True,"output_values":16384,"positions_dense":1024,"positions_local":256,
            "warmup":warmup,"pairs":pairs,"median_process_speedup":statistics.median(p["process_speedup"] for p in pairs),
            "median_operator_speedup":statistics.median(op) if all(v is not None for v in op) else None,
            "scope":"hosted CPU single original convolution, identical local edit and output crop; local cache reuse assumes unchanged source/weights outside mask; not whole-model acceleration"}
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
