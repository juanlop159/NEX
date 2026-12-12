#!/usr/bin/env python3
"""Same-binary, equal-output paired benchmark of one real CIFAR10 downsample."""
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
from cifar_stem_check import SHA,REV,digest
from taesd_check import ROOT,measured

def reference(path):
    import torch
    from torch.nn import functional as F
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    p=load_file(str(path),device="cpu")
    name="down_blocks.0.downsamplers.0.conv"
    x=torch.tensor([((i*13+7)%41-20)/16 for i in range(32*32*128)],dtype=torch.float64).reshape(1,32,32,128).permute(0,3,1,2)
    with torch.inference_mode():
        y=F.conv2d(F.pad(x,(0,1,0,1)),p[name+".weight"].double(),p[name+".bias"].double(),stride=2)
    assert tuple(y.shape)==(1,128,16,16)
    print(json.dumps(y.permute(0,2,3,1).reshape(-1).tolist()))

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=pathlib.Path,required=True)
    p.add_argument("--nex",type=pathlib.Path)
    p.add_argument("--report",type=pathlib.Path)
    p.add_argument("--reference",action="store_true")
    p.add_argument("--pairs",type=int,default=3)
    a=p.parse_args(); path=a.weights.resolve()
    assert digest(path)==SHA
    if a.reference: reference(path); return
    assert a.nex and a.nex.is_file() and a.report and not a.report.exists() and 3<=a.pairs<=10
    exe=a.nex.resolve(); source=ROOT/"tests"/"image_external"/"cifar_down2_pair.nex"
    pairs=[]; prior=None
    with tempfile.TemporaryDirectory(prefix="nex-cifar-down2-") as tmp:
        work=pathlib.Path(tmp); shutil.copyfile(path,work/"ddpm-cifar10.safetensors")
        ref,refstats=measured([sys.executable,str(pathlib.Path(__file__).resolve()),"--weights",str(path),"--reference"],work,900)
        want=json.loads(ref); assert len(want)==32768 and all(map(math.isfinite,want))
        def run(policy):
            nonlocal prior
            out,stats=measured([str(exe),"run",str(source),"0" if policy=="padded" else "1"],work,900)
            lines=out.splitlines()
            assert lines[-1]=="PASS real-weight stride-two pair"
            got=list(map(float,lines[:-1])); assert len(got)==len(want) and all(map(math.isfinite,got))
            if prior is None: prior=got
            else: assert got==prior,"direct and padded paths differ"
            errors=[x-y for x,y in zip(got,want)]
            assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,want)),max(map(abs,errors))
            return dict(stats,policy=policy,max_abs_error=max(map(abs,errors)),values=len(got))
        warmup=[run("padded"),run("direct")]
        for i in range(a.pairs):
            order=("padded","direct") if i%2==0 else ("direct","padded")
            result={name:run(name) for name in order}
            pairs.append({"order":order,"results":result,"padded_over_direct":result["padded"]["wall_seconds"]/result["direct"]["wall_seconds"]})
    summary={}
    for policy in ("padded","direct"):
        runs=[p["results"][policy] for p in pairs]
        summary[policy]={"median_seconds":statistics.median(r["wall_seconds"] for r in runs),
                         "max_peak_rss_bytes":max(r["peak_rss_bytes"] for r in runs)}
    report={"schema":"nex-cifar-down2-paired/1","source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
            "checkpoint_revision":REV,"checkpoint_sha256":SHA,"nex_binary_sha256":digest(exe),"platform":platform.platform(),"machine":platform.machine(),
            "input_shape_hwc":[32,32,128],"output_shape_hwc":[16,16,128],"exact_old_new":True,
            "reference":refstats,"warmup":warmup,"pairs":pairs,"summary":summary,
            "median_paired_speedup":statistics.median(p["padded_over_direct"] for p in pairs),
            "scope":"single learned downsample layer, same hosted binary and identical input/weights, alternating fresh processes; not complete U-Net or native speedup"}
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
