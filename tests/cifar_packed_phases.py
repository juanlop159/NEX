"""Balanced in-process phases; independent real-weight oracle, no startup speed claim."""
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
from cifar_local_sweep import fixture
from taesd_check import ROOT,measured

NAMES=("dense_packed","legacy_tiles","gather_packed")
ORDERS=((0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0))

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=pathlib.Path,required=True)
    p.add_argument("--nex",type=pathlib.Path,required=True)
    p.add_argument("--report",type=pathlib.Path,required=True)
    a=p.parse_args(); path=a.weights.resolve(); exe=a.nex.resolve()
    assert digest(path)==SHA and exe.is_file() and not a.report.exists()
    src=ROOT/"tests"/"image_external"/"cifar_packed_phases.nex"; reports=[]
    with tempfile.TemporaryDirectory(prefix="nex-packed-phases-") as tmp:
        work=pathlib.Path(tmp); shutil.copyfile(path,work/"ddpm-cifar10.safetensors")
        for f in range(4):
            raw,refstats=measured([sys.executable,str(ROOT/"tests"/"cifar_local_sweep.py"),"--weights",str(path),"--reference",str(f)],work,900)
            ref=json.loads(raw); want=ref["values"]; pos=ref["positions"]; co,_=fixture(f)
            raw,stats=measured([str(exe),"run",str(src),str(f)],work,1800)
            lines=raw.splitlines(); assert lines[-1]=="PASS in-process packed convolution phases"
            vals=list(map(float,lines[:-1])); setup,plan,count=vals[:3]
            assert count==pos and math.isfinite(setup) and setup>=0 and math.isfinite(plan) and plan>=0
            trials=[]
            for i,mode in enumerate(m for order in ORDERS for m in order):
                actual,t_plan,t_api,t_assembly,total=vals[3+5*i:8+5*i]
                assert actual==mode and all(math.isfinite(v) and v>=0 for v in (t_plan,t_api,t_assembly,total))
                assert math.isclose(total,t_plan+t_api+t_assembly,abs_tol=1e-6,rel_tol=1e-6)
                trials.append(dict(policy=NAMES[mode],plan_seconds=t_plan,api_seconds=t_api,assembly_seconds=t_assembly,total_seconds=total))
            got=vals[93:]
            assert len(got)==len(want)==pos*co and all(map(math.isfinite,got))
            assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,want))
            summary={}
            for name in NAMES:
                rows=[r for r in trials if r["policy"]==name]
                summary[name]={k:statistics.median(r[k] for r in rows) for k in ("plan_seconds","api_seconds","assembly_seconds","total_seconds")}
            reports.append(dict(fixture=f,channels=co,positions=pos,values=len(got),setup_seconds=setup,initial_plan_seconds=plan,
                                process=stats,reference=refstats,max_abs_error=max(abs(x-y) for x,y in zip(got,want)),
                                trials=trials,median=summary,exact_in_process_parity=True))
    report={"schema":"nex-cifar-packed-phases/1","source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
            "checkpoint_revision":REV,"checkpoint_sha256":SHA,"nex_binary_sha256":digest(exe),"platform":platform.platform(),
            "machine":platform.machine(),"cases":reports,"scope":"one hosted process per fixture, six balanced orders after warm-up; shared weights, exact parity, API timings include validation and dispatch; aggregate RSS only, not per-policy"}
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
