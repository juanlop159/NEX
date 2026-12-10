"""Compare dense, historical row-dispatch and batched gather at several dirty densities."""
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

def fixture(f):
    return (64 if f==0 else 32),({0} if f<=1 else {5} if f==2 else set(range(16)))

def reference(path,f):
    import torch
    from torch.nn import functional as F
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    co,mask=fixture(f)
    p=load_file(str(path),device="cpu"); name="down_blocks.0.resnets.0.conv1"
    a=torch.tensor([((i*13+7)%41-20)/16 for i in range(32*32*128)],dtype=torch.float64).reshape(1,32,32,128)
    b=a.clone()
    for i in mask: b[0,(i//4)*8+3,(i%4)*8+5,17]+=.5
    dirty=set()
    # Independent clipped receptive-field intersection at pixel resolution.
    for y in range(32):
        for x in range(32):
            if any((iy//8)*4+ix//8 in mask for iy in range(max(0,y-1),min(32,y+2)) for ix in range(max(0,x-1),min(32,x+2))):
                dirty.add((y//8)*4+x//8)
    with torch.inference_mode():
        w=p[name+".weight"][:co].double(); bias=p[name+".bias"][:co].double()
        old=F.conv2d(a.permute(0,3,1,2),w,bias,padding=1)
        new=F.conv2d(b.permute(0,3,1,2),w,bias,padding=1)
    values=[]
    for i in range(16):
        y,x=(i//4)*8,(i%4)*8
        tile=new[:,:,y:y+8,x:x+8]
        if i in dirty: values.extend(tile.permute(0,2,3,1).reshape(-1).tolist())
        else: assert torch.equal(old[:,:,y:y+8,x:x+8],tile)
    assert len(dirty)*64==(256,256,576,1024)[f]
    print(json.dumps({"positions":len(dirty)*64,"values":values}))

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=pathlib.Path,required=True)
    p.add_argument("--reference",type=int,choices=range(4))
    p.add_argument("--nex",type=pathlib.Path)
    p.add_argument("--report",type=pathlib.Path)
    a=p.parse_args(); path=a.weights.resolve()
    assert digest(path)==SHA
    if a.reference is not None: reference(path,a.reference); return
    assert a.nex and a.nex.is_file() and a.report and not a.report.exists()
    exe=a.nex.resolve(); src=ROOT/"tests"/"image_external"/"cifar_local_sweep.nex"; reports=[]
    with tempfile.TemporaryDirectory(prefix="nex-local-sweep-") as tmp:
        work=pathlib.Path(tmp); shutil.copyfile(path,work/"ddpm-cifar10.safetensors")
        for f in range(4):
            raw,refstats=measured([sys.executable,str(pathlib.Path(__file__).resolve()),"--weights",str(path),"--reference",str(f)],work,900)
            ref=json.loads(raw); want=ref["values"]; pos=ref["positions"]; co,_=fixture(f)
            assert len(want)==pos*co and all(map(math.isfinite,want))
            prior=None; names=("dense","rowwise","batched")
            def run(policy):
                nonlocal prior
                out,stats=measured([str(exe),"run",str(src),str(names.index(policy)),str(f)],work,900)
                lines=out.splitlines(); assert lines[-1]=="PASS selective convolution density sweep"
                seconds,positions,total=map(float,lines[:3]); got=list(map(float,lines[3:-1]))
                assert math.isfinite(seconds) and seconds>=0 and total==pos and positions==(1024 if policy=="dense" else pos)
                assert len(got)==len(want) and all(map(math.isfinite,got))
                if prior is None: prior=got
                else: assert got==prior,(f,policy,"exact parity")
                assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,want)),(f,policy,"independent oracle")
                return dict(stats,operator_seconds=seconds,positions=int(positions),max_abs_error=max(abs(x-y) for x,y in zip(got,want)))
            warmup={k:run(k) for k in names}
            pairs=[]
            for i in range(3):
                order=names[i:]+names[:i]; result={k:run(k) for k in order}; pairs.append({"order":order,"results":result})
            summary={}
            for k in names:
                runs=[p["results"][k] for p in pairs]
                summary[k]={"median_operator_seconds":statistics.median(r["operator_seconds"] for r in runs),
                            "median_process_seconds":statistics.median(r["wall_seconds"] for r in runs),
                            "max_peak_rss_bytes":max(r["peak_rss_bytes"] for r in runs)}
            speed={}
            for k in ("rowwise","batched"):
                speed[k]={"process":statistics.median(p["results"]["dense"]["wall_seconds"]/p["results"][k]["wall_seconds"] for p in pairs),
                          "operator":statistics.median(p["results"]["dense"]["operator_seconds"]/p["results"][k]["operator_seconds"] for p in pairs) if all(p["results"][k]["operator_seconds"]>0 for p in pairs) else None}
            reports.append({"fixture":f,"output_channels":co,"selected_positions":pos,"values":len(want),"exact_parity":True,
                            "reference":refstats,"warmup":warmup,"pairs":pairs,"summary":summary,"paired_dense_over":speed})
    report={"schema":"nex-cifar-local-sweep/1","source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
            "checkpoint_revision":REV,"checkpoint_sha256":SHA,"nex_binary_sha256":digest(exe),"platform":platform.platform(),
            "machine":platform.machine(),"cases":reports,"scope":"single original-weight convolution, equal output crop per fixture, operator time includes mask/dispatch/assembly; no full-model speed claim"}
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
