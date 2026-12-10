"""Independent FP64 scalar oracle and paired normalization scope timings."""
import argparse
import json
import math
import pathlib
import platform
import statistics
import subprocess
import tempfile
from cifar_stem_check import digest
from taesd_check import ROOT, measured

ORDER=(0,1,1,0,0,1)
GROUPS=(1,2,4,8,0)
def reference():
    x=[((i*13+7)%41-20)/16 for i in range(32768)]
    gain=[1+(i%3)/8 for i in range(32)]
    bias=[(i%5-2)/16 for i in range(32)]
    out=[]
    for f,groups in enumerate(GROUPS):
        for g in range(groups):
            x[((f*137+g*31)%1024)*32+g*4]+=.125
        frame=[0.0]*32768
        for g in range(8):
            ids=[i*32+g*4+j for i in range(1024) for j in range(4)]
            mean=math.fsum(x[i] for i in ids)/4096
            den=math.sqrt(math.fsum((x[i]-mean)**2 for i in ids)/4096+1e-5)
            for i in ids: frame[i]=(x[i]-mean)/den*gain[i%32]+bias[i%32]
        out.extend(frame)
    return out
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nex",type=pathlib.Path,required=True)
    p.add_argument("--report",type=pathlib.Path,required=True)
    a=p.parse_args(); exe=a.nex.resolve()
    assert exe.is_file() and not a.report.exists()
    src=ROOT/"tests"/"image_external"/"groupnorm_scope_bench.nex"
    with tempfile.TemporaryDirectory() as tmp:
        raw,stats=measured([str(exe),"run",str(src)],pathlib.Path(tmp),1800)
    lines=raw.splitlines(); assert lines[-1]=="PASS controlled normalization scope benchmark"
    vals=list(map(float,lines[:-1])); trials=[]
    for i,mode in enumerate(ORDER):
        at=16*i; assert vals[at]==mode
        frames=[]
        for f,groups in enumerate(GROUPS):
            elapsed,work,changed=vals[at+1+3*f:at+4+3*f]
            assert math.isfinite(elapsed) and elapsed>=0
            assert work==(1024 if groups else 0)
            assert changed==int(changed) and 0<=changed<=1024
            frames.append(dict(groups_changed=groups,seconds=elapsed,evaluated_pixels=int(work),
                               changed_output_pixels=int(changed)))
        trials.append(dict(policy="grouped" if mode else "global",frames=frames))
    got=vals[96:]; want=reference()
    assert len(got)==len(want)==163840 and all(map(math.isfinite,got))
    assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,want))
    ratios=[[] for _ in GROUPS]
    for i in range(0,6,2):
        pair={r["policy"]:r["frames"] for r in trials[i:i+2]}
        for f in range(5):
            b=pair["grouped"][f]["seconds"]
            if b>0: ratios[f].append(pair["global"][f]["seconds"]/b)
    report=dict(schema="nex-groupnorm-scope/1",source_commit=subprocess.check_output(
      ["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
      binary_sha256=digest(exe),platform=platform.platform(),machine=platform.machine(),
      values=len(got),max_abs_error=max(abs(x-y) for x,y in zip(got,want)),
      exact_dense_parity=True,groups_changed=GROUPS,paired_global_over_grouped=ratios,
      median_by_frame=[statistics.median(r) if len(r)==3 else None for r in ratios],
      trials=trials,process=stats,scope="synthetic norm-only graph, 32x32x32, eight groups; "
      "timed updates include mask and state overhead, exclude graph initialization; RSS aggregate only")
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
