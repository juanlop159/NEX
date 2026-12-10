"""Paired normalization crossover calibration; no automatic default selection."""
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
from groupnorm_scope_bench import reference
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nex",type=pathlib.Path,required=True)
    p.add_argument("--report",type=pathlib.Path,required=True)
    p.add_argument("--cutoff",type=int,required=True,choices=range(1,9))
    a=p.parse_args(); exe=a.nex.resolve()
    assert exe.is_file() and not a.report.exists()
    src=ROOT/"tests"/"image_external"/"groupnorm_calibrated_bench.nex"
    with tempfile.TemporaryDirectory() as tmp:
        raw,stats=measured([str(exe),"run",str(src),str(a.cutoff)],pathlib.Path(tmp),1800)
    lines=raw.splitlines(); assert lines[-1]=="PASS calibrated normalization scope benchmark"
    vals=list(map(float,lines[:-1])); trials=[]
    for i,mode in enumerate(ORDER):
        at=21*i; assert vals[at]==mode
        frames=[]
        for f,groups in enumerate(GROUPS):
            elapsed,work,changed,evaluated=vals[at+1+4*f:at+5+4*f]
            assert math.isfinite(elapsed) and elapsed>=0
            assert work==(1024 if groups else 0)
            assert changed==int(changed) and 0<=changed<=1024
            assert evaluated==(8 if groups and (mode==0 or groups>=a.cutoff) else groups)
            frames.append(dict(groups_changed=groups,groups_evaluated=int(evaluated),seconds=elapsed,evaluated_pixels=int(work),
                               changed_output_pixels=int(changed)))
        trials.append(dict(policy="calibrated" if mode else "global",frames=frames))
    got=vals[126:]; want=reference()
    assert len(got)==len(want)==163840 and all(map(math.isfinite,got))
    assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,want))
    ratios=[[] for _ in GROUPS]
    for i in range(0,6,2):
        pair={r["policy"]:r["frames"] for r in trials[i:i+2]}
        for f in range(5):
            b=pair["calibrated"][f]["seconds"]
            if b>0: ratios[f].append(pair["global"][f]["seconds"]/b)
    report=dict(schema="nex-groupnorm-calibrated/1",cutoff=a.cutoff,source_commit=subprocess.check_output(
      ["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
      binary_sha256=digest(exe),platform=platform.platform(),machine=platform.machine(),
      values=len(got),max_abs_error=max(abs(x-y) for x,y in zip(got,want)),
      exact_dense_parity=True,groups_changed=GROUPS,paired_global_over_calibrated=ratios,
      median_by_frame=[statistics.median(r) if len(r)==3 else None for r in ratios],
      trials=trials,process=stats,scope="synthetic norm-only graph, 32x32x32, eight groups; "
      "timed updates include mask and state overhead, exclude graph initialization; RSS aggregate only")
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
