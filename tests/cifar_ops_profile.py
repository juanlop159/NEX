#!/usr/bin/env python3
"""Same-binary real-weight operator pairs and full graph block profile."""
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
from cifar_full_check import config
from taesd_check import ROOT,measured

STAGES=("time","conv_in","down0","down1","down2","down3","mid","up0","up1","up2","up3","conv_out")

def reference(path,task):
    import torch
    from torch.nn import functional as F
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    p=load_file(str(path),device="cpu")
    x=torch.tensor([((i*13+7)%41-20)/16 for i in range(32*32*128)],dtype=torch.float64).reshape(1,32,32,128).permute(0,3,1,2)
    with torch.inference_mode():
        if task==0:
            name="down_blocks.0.resnets.0.conv1"
            y=F.conv2d(x,p[name+".weight"][:64].double(),p[name+".bias"][:64].double(),padding=1)
        else:
            name="down_blocks.0.resnets.0.norm1"
            y=F.silu(F.group_norm(x,32,p[name+".weight"].double(),p[name+".bias"].double(),1e-6))
    print(json.dumps(y.permute(0,2,3,1).reshape(-1).tolist()))

def errors(got,want,tag):
    assert len(got)==len(want) and all(map(math.isfinite,got)) and all(map(math.isfinite,want)),tag
    diff=[x-y for x,y in zip(got,want)]
    assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,want)),(tag,max(map(abs,diff)))
    return max(map(abs,diff))

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=pathlib.Path,required=True)
    p.add_argument("--nex",type=pathlib.Path)
    p.add_argument("--report",type=pathlib.Path)
    p.add_argument("--reference",type=int,choices=(0,1))
    p.add_argument("--pairs",type=int,default=3)
    a=p.parse_args(); path=a.weights.resolve()
    assert digest(path)==SHA
    if a.reference is not None: reference(path,a.reference); return
    assert a.nex and a.nex.is_file() and a.report and not a.report.exists() and 3<=a.pairs<=10
    exe=a.nex.resolve(); script=pathlib.Path(__file__).resolve()
    src=ROOT/"tests"/"image_external"/"cifar_ops_pair.nex"
    operators={}
    with tempfile.TemporaryDirectory(prefix="nex-cifar-ops-") as tmp:
        work=pathlib.Path(tmp); shutil.copyfile(path,work/"ddpm-cifar10.safetensors")
        for task,name,count in ((0,"conv_spatial_blocks",65536),(1,"groupnorm_silu",131072)):
            ref,refstats=measured([sys.executable,str(script),"--weights",str(path),"--reference",str(task)],work,900)
            want=json.loads(ref); assert len(want)==count
            prior=None
            def run(policy):
                nonlocal prior
                out,stats=measured([str(exe),"run",str(src),str(task),"0" if policy=="reference" else "1"],work,900)
                lines=out.splitlines(); assert lines[-1]=="PASS real-weight operator pair"
                seconds=float(lines[0]); assert math.isfinite(seconds) and seconds>=0
                got=list(map(float,lines[1:-1]))
                err=errors(got,want,(task,policy))
                if prior is None: prior=got
                else: assert got==prior,(task,policy,"old/new exact mismatch")
                return dict(stats,operator_seconds=seconds,max_abs_error=err,values=len(got))
            warmup=[run("reference"),run("direct")]
            pairs=[]
            for i in range(a.pairs):
                order=("reference","direct") if i%2==0 else ("direct","reference")
                results={policy:run(policy) for policy in order}
                r,d=results["reference"],results["direct"]
                pairs.append({"order":order,"results":results,
                              "process_speedup":r["wall_seconds"]/d["wall_seconds"],
                              "operator_speedup":r["operator_seconds"]/d["operator_seconds"] if d["operator_seconds"]>0 else None})
            summary={}
            for policy in ("reference","direct"):
                runs=[pair["results"][policy] for pair in pairs]
                summary[policy]={"median_process_seconds":statistics.median(r["wall_seconds"] for r in runs),
                                 "median_operator_seconds":statistics.median(r["operator_seconds"] for r in runs),
                                 "max_peak_rss_bytes":max(r["peak_rss_bytes"] for r in runs)}
            speed=[pair["operator_speedup"] for pair in pairs]
            operators[name]={"values":count,"exact_old_new":True,"reference":refstats,"warmup":warmup,"pairs":pairs,"summary":summary,
                             "median_paired_process_speedup":statistics.median(p["process_speedup"] for p in pairs),
                             "median_paired_operator_speedup":statistics.median(speed) if all(v is not None for v in speed) else None}
        cfg=work/"config.json"; cfg.write_text(json.dumps(config()))
        raw,refstats=measured([sys.executable,str(ROOT/"tests"/"cifar_full_check.py"),"--weights",str(path),"--config",str(cfg),"--reference","32"],work,1800)
        want=json.loads(raw)
        raw,stats=measured([str(exe),"run",str(ROOT/"tests"/"image_external"/"cifar_profile.nex")],work,1800)
        lines=raw.splitlines(); assert lines[-1]=="PASS CIFAR10 block profile"
        times=list(map(float,lines[:12])); got=list(map(float,lines[12:-1]))
        assert len(times)==12 and all(math.isfinite(x) and x>=0 for x in times)
        assert got[:36:3]==want[:36:3]
        err=errors(got,want,"profile")
        total=math.fsum(times); assert total>0
        profile=dict(stats,reference=refstats,max_abs_error=err,stages=[{"stage":name,"seconds":sec,"fraction":sec/total} for name,sec in zip(STAGES,times)],profiled_seconds=total)
    report={"schema":"nex-cifar-operators-profile/1","source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
            "checkpoint_revision":REV,"checkpoint_sha256":SHA,"nex_binary_sha256":digest(exe),"platform":platform.platform(),"machine":platform.machine(),
            "operators":operators,"profile":profile,"scope":"hosted CPU, alternating fresh process pairs; operator timers exclude weight load and output formatting; full graph times include weight reads and trace overhead per block, not an exclusive kernel profiler"}
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
