"""All-changing original-weight sliced residual DAG density sweep."""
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
CHANGED=(-1,1,4,16,128)
def edit_positions(f):
    return [(37+f*11+i*17)%256 for i in range(CHANGED[f])] if f else []
def expected_work(f):
    if f==0: return 256
    return len({(y+dy)*16+x+dx for at in edit_positions(f)
                for y,x in [divmod(at,16)] for dy in (-1,0,1) for dx in (-1,0,1)
                if 0<=y+dy<16 and 0<=x+dx<16})
FIRST=tuple(expected_work(f) for f in range(5))
def reference(path,bridge):
    import torch
    from torch.nn import functional as F
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    p=load_file(str(path),device="cpu")
    root="down_blocks.0.resnets.0."
    w1=p[root+"conv1.weight"][:32,:32].double()
    w2=p[root+"conv2.weight"][:32,:32].double()
    b1=p[root+"conv1.bias"][:32].double()
    b2=p[root+"conv2.bias"][:32].double()
    gain=p[root+"norm2.weight"][:32].double()
    bias=p[root+"norm2.bias"][:32].double()
    x=torch.tensor([((i*13+7)%41-20)/16 for i in range(8192)],dtype=torch.float64).reshape(1,16,16,32)
    out=[]
    for f in range(5):
        for at in edit_positions(f):
            y,xpos=divmod(at,16)
            x[0,y,xpos,17]+=.125
        with torch.inference_mode():
            z=x.permute(0,3,1,2)
            y=F.conv2d(z,w1,b1,padding=1)
            y=F.group_norm(y,8,gain,bias,1e-5) if bridge else F.relu(y)
            y=F.conv2d(y,w2,b2,padding=1)+z
        out.extend(y.permute(0,2,3,1).reshape(-1).tolist())
    print(json.dumps(out))
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=pathlib.Path,required=True)
    p.add_argument("--reference",type=int,choices=(0,1))
    p.add_argument("--nex",type=pathlib.Path)
    p.add_argument("--report",type=pathlib.Path)
    a=p.parse_args(); path=a.weights.resolve(); assert digest(path)==SHA
    if a.reference is not None: reference(path,a.reference); return
    assert a.nex and a.nex.is_file() and a.report and not a.report.exists()
    exe=a.nex.resolve(); src=ROOT/"tests"/"image_external"/"cifar_residual_density.nex"
    cases=[]
    with tempfile.TemporaryDirectory(prefix="nex-residual-graph-") as tmp:
        work=pathlib.Path(tmp); shutil.copyfile(path,work/"ddpm-cifar10.safetensors")
        for bridge in (0,1):
            raw,refstats=measured([sys.executable,str(pathlib.Path(__file__).resolve()),"--weights",str(path),"--reference",str(bridge)],work,900)
            want=json.loads(raw); assert len(want)==40960 and all(map(math.isfinite,want))
            raw,stats=measured([str(exe),"run",str(src),str(bridge)],work,1800)
            lines=raw.splitlines(); assert lines[-1]=="PASS original-weight sliced residual graph density sweep"
            vals=list(map(float,lines[:-1])); trials=[]
            for i,mode in enumerate(ORDER):
                at=21*i; assert vals[at]==mode; frames=[]
                for f in range(5):
                    elapsed,first,second,changed=vals[at+1+4*f:at+5+4*f]
                    assert math.isfinite(elapsed) and elapsed>=0
                    assert first==(FIRST[f] if mode else 256)
                    assert changed==(CHANGED[f] if mode else -1)
                    assert second==int(second) and 0<=second<=256
                    if not mode or f==0: assert second==256
                    frames.append(dict(frame=f,seconds=elapsed,conv1_positions=int(first),conv2_positions=int(second),changed_source_pixels=int(changed)))
                trials.append(dict(policy="persistent" if mode else "dense",frames=frames,seconds=math.fsum(f["seconds"] for f in frames)))
            got=vals[126:]; assert len(got)==len(want) and all(map(math.isfinite,got))
            assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,want))
            ratios=[]; changed_ratios=[]; frame_ratios=[[] for _ in range(5)]
            for i in range(0,6,2):
                pair={r["policy"]:r["seconds"] for r in trials[i:i+2]}
                if pair["persistent"]>0: ratios.append(pair["dense"]/pair["persistent"])
                paired={r["policy"]:r["frames"] for r in trials[i:i+2]}
                d=paired["dense"]; q=paired["persistent"]
                for f in range(5):
                    if q[f]["seconds"]>0: frame_ratios[f].append(d[f]["seconds"]/q[f]["seconds"])
                q_changed=math.fsum(r["seconds"] for r in q[1:])
                if q_changed>0: changed_ratios.append(math.fsum(r["seconds"] for r in d[1:])/q_changed)
            cases.append(dict(bridge="groupnorm" if bridge else "relu",values=len(got),max_abs_error=max(abs(x-y) for x,y in zip(got,want)),exact_in_process_parity=True,
                              trials=trials,median_paired_dense_over_persistent=statistics.median(ratios) if len(ratios)==3 else None,
                              median_paired_changed_frames=statistics.median(changed_ratios) if len(changed_ratios)==3 else None,
                              median_paired_by_frame=[statistics.median(r) if len(r)==3 else None for r in frame_ratios],
                              process=stats,reference=refstats))
    report={"schema":"nex-cifar-residual-density/1","source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
            "checkpoint_revision":REV,"checkpoint_sha256":SHA,"nex_binary_sha256":digest(exe),"platform":platform.platform(),"machine":platform.machine(),
            "cases":cases,"scope":"two original convolution channel slices and residual join; ReLU or 8-group norm bridge with sliced norm parameters; synthetic 16x16x32 sequence with 1,4,16,128 changed pixels and no repeated frames, not original full residual block or model; dense control has no sessions; initial persistent construction counted; aggregate RSS only"}
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
