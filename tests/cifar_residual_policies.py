"""Paired fixed-policy calibration on an all-changing original-weight slice.

No automatic deployment decision; repeat on an idle target and held-out
sequences. Timings include materialised final output and initialization.
"""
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
from cifar_residual_density import FIRST,CHANGED

ORDER=(0,1,1,0,0,2,2,0,0,1,2,0)
POLICIES=("persistent","local","calibrated")
SECOND=((256,15,47,131,241),(256,256,256,256,256))
def median3(xs):
    return statistics.median(xs) if len(xs)==3 else None
def ratio(a,b):
    return a/b if b>0 else None
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=pathlib.Path,required=True)
    p.add_argument("--nex",type=pathlib.Path,required=True)
    p.add_argument("--report",type=pathlib.Path,required=True)
    p.add_argument("--cutoff1",type=int,required=True)
    p.add_argument("--cutoff2",type=int,required=True)
    a=p.parse_args(); path=a.weights.resolve()
    assert 1<=a.cutoff1<=256 and 1<=a.cutoff2<=256
    assert digest(path)==SHA and a.nex.is_file() and not a.report.exists()
    exe=a.nex.resolve()
    src=ROOT/"tests"/"image_external"/"cifar_residual_policies.nex"
    reference=pathlib.Path(__file__).with_name("cifar_residual_density.py").resolve()
    cases=[]
    with tempfile.TemporaryDirectory(prefix="nex-residual-policies-") as tmp:
        work=pathlib.Path(tmp); shutil.copyfile(path,work/"ddpm-cifar10.safetensors")
        for bridge in (0,1):
            raw,refstats=measured([sys.executable,str(reference),"--weights",str(path),"--reference",str(bridge)],work,900)
            want=json.loads(raw); assert len(want)==40960 and all(map(math.isfinite,want))
            raw,stats=measured([str(exe),"run",str(src),str(bridge),str(a.cutoff1),str(a.cutoff2)],work,3600)
            lines=raw.splitlines(); assert lines[-1]=="PASS original-weight sliced residual policy comparison"
            vals=list(map(float,lines[:-1])); trials=[]
            for i,mode in enumerate(ORDER):
                at=31*i; assert vals[at]==mode; frames=[]
                for f in range(5):
                    elapsed,first,second,changed,bw,jw=vals[at+1+6*f:at+7+6*f]
                    assert math.isfinite(elapsed) and elapsed>=0
                    assert changed==CHANGED[f]
                    exp1=FIRST[f]; exp2=SECOND[bridge][f]
                    if mode==2:
                        if exp1>=a.cutoff1: exp1=256
                        if exp2>=a.cutoff2: exp2=256
                    assert first==exp1 and second==exp2,(bridge,mode,f,first,second)
                    assert all(z==int(z) and 0<=z<=256 for z in (bw,jw))
                    if mode==0 or f==0: assert bw==jw==256
                    if bridge: assert bw==256
                    frames.append(dict(frame=f,seconds=elapsed,conv1_positions=int(first),
                                       conv2_positions=int(second),bridge_positions=int(bw),
                                       join_positions=int(jw),changed_source_pixels=int(changed)))
                trials.append(dict(policy=POLICIES[mode],frames=frames,
                                   seconds=math.fsum(f["seconds"] for f in frames)))
            got=vals[31*len(ORDER):]; assert len(got)==len(want) and all(map(math.isfinite,got))
            assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,want))
            pairs={"local":[],"calibrated":[]}
            for i in range(0,len(trials),2):
                pair={r["policy"]:r for r in trials[i:i+2]}
                other=next(k for k in pair if k!="persistent")
                base=pair["persistent"]; candidate=pair[other]
                d=base["frames"]; q=candidate["frames"]
                pairs[other].append(dict(all_frames=ratio(base["seconds"],candidate["seconds"]),
                    changed_frames=ratio(math.fsum(f["seconds"] for f in d[1:]),
                                         math.fsum(f["seconds"] for f in q[1:])),
                    by_frame=[ratio(x["seconds"],y["seconds"]) for x,y in zip(d,q)]))
            medians={}
            for policy,rows in pairs.items():
                medians[policy]=dict(all_frames=median3([r["all_frames"] for r in rows if r["all_frames"] is not None]),
                  changed_frames=median3([r["changed_frames"] for r in rows if r["changed_frames"] is not None]),
                  by_frame=[median3([r["by_frame"][f] for r in rows if r["by_frame"][f] is not None]) for f in range(5)])
            cases.append(dict(bridge="groupnorm" if bridge else "relu",values=len(got),
                              max_abs_error=max(abs(x-y) for x,y in zip(got,want)),
                              exact_dense_parity=True,trials=trials,paired_ratios=pairs,
                              median_paired_persistent_over_policy=medians,
                              process=stats,reference=refstats))
    report=dict(schema="nex-cifar-residual-policies/1",source_commit=subprocess.check_output(
        ["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
        checkpoint_revision=REV,checkpoint_sha256=SHA,nex_binary_sha256=digest(exe),
        platform=platform.platform(),machine=platform.machine(),cutoff1=a.cutoff1,cutoff2=a.cutoff2,
        cases=cases,scope="synthetic changing 16x16x32 original-weight slices; not a full block/model; "
        "paired persistent vs local or calibrated, each with fresh session; independent dense output oracle; "
        "fixed thresholds, not an automatic policy; aggregate process RSS only")
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
