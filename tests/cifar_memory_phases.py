"""Matched scalar/runtime phase timing with an original-weight session."""
import argparse
import json
import math
import pathlib
import platform
import shutil
import statistics
import subprocess
import tempfile
from cifar_stem_check import SHA,REV,digest
from taesd_check import ROOT,measured

PHASES=("validate","diff_with_validation","copy","materialise")
ORDER=(0,1,1,0)*3

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=pathlib.Path,required=True)
    p.add_argument("--nex",type=pathlib.Path,required=True)
    p.add_argument("--report",type=pathlib.Path,required=True)
    a=p.parse_args(); path=a.weights.resolve(); exe=a.nex.resolve()
    assert digest(path)==SHA and exe.is_file() and not a.report.exists()
    src=ROOT/"tests"/"image_external"/"cifar_memory_phases.nex"
    with tempfile.TemporaryDirectory(prefix="nex-memory-phases-") as tmp:
        work=pathlib.Path(tmp); shutil.copyfile(path,work/"ddpm-cifar10.safetensors")
        raw,stats=measured([str(exe),"run",str(src)],work,900)
    lines=raw.splitlines(); assert lines[-1]=="PASS tensor memory phases"
    values=list(map(float,lines[:-1])); assert len(values)==144
    cases=[]
    for changed in range(2):
        trials=[]
        for j,fast in enumerate(ORDER):
            i=(changed*12+j)*6
            assert values[i:i+2]==[changed,fast]
            times=values[i+2:i+6]; assert all(math.isfinite(v) and v>=0 for v in times)
            trials.append({"policy":"runtime" if fast else "scalar",**dict(zip(PHASES,times))})
        summary={}
        for policy in ("scalar","runtime"):
            summary[policy]={k:statistics.median(r[k] for r in trials if r["policy"]==policy) for k in PHASES}
        ratio={}
        for k in PHASES:
            pairs=[]
            for j in range(0,12,2):
                group={r["policy"]:r for r in trials[j:j+2]}
                t=group["runtime"][k]
                if t>0: pairs.append(group["scalar"][k]/t)
            ratio[k]=statistics.median(pairs) if len(pairs)==6 else None
        cases.append(dict(changed_pixels=changed,trials=trials,medians_seconds=summary,median_paired_scalar_over_runtime=ratio))
    report={"schema":"nex-tensor-memory-phases/1","source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
            "checkpoint_revision":REV,"checkpoint_sha256":SHA,"nex_binary_sha256":digest(exe),"platform":platform.platform(),
            "machine":platform.machine(),"process":stats,"cases":cases,"exact_phase_outputs":True,
            "input_scalars":131072,"output_scalars":32768,
            "scope":"matched scalar/runtime operations, same session, no-op and one-pixel change; validation and diff overlap by design, do not add medians; materialization of previous snapshot, not an updated frame; complete sequence remains a separate gate"}
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
