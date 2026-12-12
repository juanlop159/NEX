"""Original-weight dense vs persistent convolution sequence, exact output parity."""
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

ORDER=(0,1,1,0,0,1)
CHANGED=(-1,1,0,1,16)
SELECTED=(1024,256,0,576,1024)

def reference(path):
    import torch
    from torch.nn import functional as F
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    p=load_file(str(path),device="cpu"); name="down_blocks.0.resnets.0.conv1"
    x=torch.tensor([((i*13+7)%41-20)/16 for i in range(32*32*128)],dtype=torch.float64).reshape(1,32,32,128)
    w=p[name+".weight"][:32].double(); b=p[name+".bias"][:32].double()
    out=[]
    for f in range(5):
        if f==1: x[0,3,5,17]+=.5
        if f==3: x[0,11,13,17]-=.25
        if f==4:
            for i in range(16): x[0,(i//4)*8+3,(i%4)*8+5,17]+=.125
        with torch.inference_mode(): y=F.conv2d(x.permute(0,3,1,2),w,b,padding=1)
        out.extend(y.permute(0,2,3,1).reshape(-1).tolist())
    print(json.dumps(out))

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=pathlib.Path,required=True)
    p.add_argument("--reference",action="store_true")
    p.add_argument("--nex",type=pathlib.Path)
    p.add_argument("--report",type=pathlib.Path)
    a=p.parse_args(); path=a.weights.resolve()
    assert digest(path)==SHA
    if a.reference: reference(path); return
    assert a.nex and a.nex.is_file() and a.report and not a.report.exists()
    exe=a.nex.resolve(); src=ROOT/"tests"/"image_external"/"cifar_conv_session.nex"
    with tempfile.TemporaryDirectory(prefix="nex-cifar-session-") as tmp:
        work=pathlib.Path(tmp); shutil.copyfile(path,work/"ddpm-cifar10.safetensors")
        raw,refstats=measured([sys.executable,str(pathlib.Path(__file__).resolve()),"--weights",str(path),"--reference"],work,900)
        want=json.loads(raw); assert len(want)==163840 and all(map(math.isfinite,want))
        raw,stats=measured([str(exe),"run",str(src)],work,1800)
    lines=raw.splitlines(); assert lines[-1]=="PASS real-weight persistent convolution sequence"
    vals=list(map(float,lines[:-1])); setup=vals[0]; assert math.isfinite(setup) and setup>=0
    trials=[]
    for i,mode in enumerate(ORDER):
        base=1+26*i; assert vals[base]==mode
        frames=[]
        for f in range(5):
            compute,materialise,total,changed,positions=vals[base+1+f*5:base+6+f*5]
            assert all(math.isfinite(v) and v>=0 for v in (compute,materialise,total))
            assert math.isclose(total,compute+materialise,abs_tol=1e-6,rel_tol=1e-6)
            assert (changed,positions)==((CHANGED[f],SELECTED[f]) if mode else (-1,1024))
            frames.append(dict(frame=f,compute_seconds=compute,materialise_seconds=materialise,total_seconds=total,
                               changed_source_pixels=int(changed),selected_positions=int(positions)))
        trials.append(dict(policy="session" if mode else "dense",frames=frames,total_seconds=math.fsum(f["total_seconds"] for f in frames)))
    got=vals[157:]; assert len(got)==len(want) and all(map(math.isfinite,got))
    assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,want))
    paired=[]
    for i in range(0,6,2):
        group={r["policy"]:r for r in trials[i:i+2]}
        d,s=group["dense"],group["session"]
        paired.append(d["total_seconds"]/s["total_seconds"] if s["total_seconds"]>0 else None)
    report={"schema":"nex-cifar-conv-session/1","source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
            "checkpoint_revision":REV,"checkpoint_sha256":SHA,"nex_binary_sha256":digest(exe),"platform":platform.platform(),
            "machine":platform.machine(),"setup_seconds":setup,"process":stats,"reference":refstats,"values":len(got),
            "max_abs_error":max(abs(x-y) for x,y in zip(got,want)),"exact_in_process_parity":True,
            "trials":trials,"median_paired_sequence_speedup":statistics.median(paired) if all(x is not None for x in paired) else None,
            "selected_positions_session":sum(SELECTED),"positions_dense":5120,
            "scope":"single learned convolution, five full materialised outputs, shared weights and three alternating sequence pairs; session initial cache construction counted, output checks outside timers, aggregate RSS only"}
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
