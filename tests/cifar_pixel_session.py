"""Original-weight dense/tile/pixel session sequence, exact output parity."""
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

from cifar_conv_session import reference
ORDERS=((0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0))
ORDER=tuple(m for order in ORDERS for m in order)
NAMES=("dense","tile","pixel")
CHANGED=(-1,1,0,1,16)
SELECTED=((1024,)*5,(1024,256,0,576,1024),(1024,9,0,9,144))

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
    exe=a.nex.resolve(); src=ROOT/"tests"/"image_external"/"cifar_pixel_session.nex"
    with tempfile.TemporaryDirectory(prefix="nex-cifar-session-") as tmp:
        work=pathlib.Path(tmp); shutil.copyfile(path,work/"ddpm-cifar10.safetensors")
        raw,refstats=measured([sys.executable,str(pathlib.Path(__file__).resolve()),"--weights",str(path),"--reference"],work,900)
        want=json.loads(raw); assert len(want)==163840 and all(map(math.isfinite,want))
        raw,stats=measured([str(exe),"run",str(src)],work,1800)
    lines=raw.splitlines(); assert lines[-1]=="PASS real-weight pixel convolution sequence"
    vals=list(map(float,lines[:-1])); setup=vals[0]; assert math.isfinite(setup) and setup>=0
    trials=[]
    for i,mode in enumerate(ORDER):
        base=1+26*i; assert vals[base]==mode
        frames=[]
        for f in range(5):
            compute,materialise,total,changed,positions=vals[base+1+f*5:base+6+f*5]
            assert all(math.isfinite(v) and v>=0 for v in (compute,materialise,total))
            assert math.isclose(total,compute+materialise,abs_tol=1e-6,rel_tol=1e-6)
            assert (changed,positions)==(CHANGED[f] if mode else -1,SELECTED[mode][f])
            frames.append(dict(frame=f,compute_seconds=compute,materialise_seconds=materialise,total_seconds=total,
                               changed_source_pixels=int(changed),selected_positions=int(positions)))
        trials.append(dict(policy=NAMES[mode],frames=frames,total_seconds=math.fsum(f["total_seconds"] for f in frames)))
    got=vals[1+26*len(ORDER):]; assert len(got)==len(want) and all(map(math.isfinite,got))
    assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,want))
    paired={"tile":[],"pixel":[]}
    for i in range(0,len(ORDER),3):
        group={r["policy"]:r for r in trials[i:i+3]}
        for name in paired:
            d,s=group["dense"],group[name]
            paired[name].append(d["total_seconds"]/s["total_seconds"] if s["total_seconds"]>0 else None)
    report={"schema":"nex-cifar-pixel-session/1","source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
            "checkpoint_revision":REV,"checkpoint_sha256":SHA,"nex_binary_sha256":digest(exe),"platform":platform.platform(),
            "machine":platform.machine(),"setup_seconds":setup,"process":stats,"reference":refstats,"values":len(got),
            "max_abs_error":max(abs(x-y) for x,y in zip(got,want)),"exact_in_process_parity":True,
            "trials":trials,"median_paired_dense_over":{k:statistics.median(v) if all(x is not None for x in v) else None for k,v in paired.items()},
            "convolution_positions":dict(zip(NAMES,map(sum,SELECTED))),
            "scope":"one original-weight convolution, five full outputs, shared weights and all six policy orders; initialization, change detection, state copies and materialisation counted, aggregate RSS only"}
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
