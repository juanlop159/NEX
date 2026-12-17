"""Compare resident pairwise and centered moments on equivalent workloads.

Objective timing is internal to each process, after fixture setup and a warmup;
it includes validation, allocations, full gradients and checksum sampling.
"""
import argparse
import json
import math
from pathlib import Path
import platform
import os
import shutil
import statistics
import subprocess
import tempfile
from nex_rust_video_identity_benchmark import ROOT,ENV,FLAGS,digest,expected,validate_payload,unique_object,reject_constant
from nex_video_runtime_attribution import run

ENTRY=ROOT/"tools/creator_video_identity_resident_bench.nex"
RUST=ROOT/"tests/rust/video_identity_resident.rs"
CASES=((7,8,8,0),(7,8,8,1),(16,16,16,0),(16,16,16,1),
       (32,32,16,0),(32,32,16,1),(64,32,16,0),(64,32,16,1))
NAMES=("nex_pairwise","nex_moments","rust_pairwise","rust_moments")

def validate(raw,want,wall):
    got=json.loads(raw,object_pairs_hook=unique_object,parse_constant=reject_constant)
    assert isinstance(got,dict) and "objective_seconds" in got
    elapsed=got.pop("objective_seconds")
    assert type(elapsed) in (int,float) and math.isfinite(elapsed) and 0<elapsed<=wall
    errors=validate_payload(json.dumps(got,allow_nan=False),want)
    return elapsed,errors

def compare(commands,want,work,trials,repeats):
    assert tuple(commands)==NAMES
    times={name:[] for name in NAMES};walls={name:[] for name in NAMES}
    errors={name:{} for name in NAMES}
    for name,cmd in commands.items():
        wall,raw=run(cmd,work);validate(raw,want,wall)
    for trial in range(trials):
        order=NAMES[trial%4:]+NAMES[:trial%4]
        if trial%2:order=order[::-1]
        for name in order:
            wall,raw=run(commands[name],work)
            elapsed,err=validate(raw,want,wall)
            times[name].append(elapsed);walls[name].append(wall)
            for key,v in err.items():errors[name][key]=max(errors[name].get(key,0.),v)
    med={name:statistics.median(v) for name,v in times.items()}
    return dict(objective_seconds=times,process_seconds=walls,median_objective_seconds=med,
                median_seconds_per_call={name:v/repeats for name,v in med.items()},
                nex_pairwise_over_moments=med["nex_pairwise"]/med["nex_moments"],
                rust_pairwise_over_moments=med["rust_pairwise"]/med["rust_moments"],
                nex_over_rust_pairwise=med["nex_pairwise"]/med["rust_pairwise"],
                nex_over_rust_moments=med["nex_moments"]/med["rust_moments"],
                max_abs_error=errors)

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("nex",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--trials",type=int,default=5);p.add_argument("--quick",action="store_true")
    a=p.parse_args()
    if not 3<=a.trials<=15 or a.out.exists():raise ValueError("invalid trials or existing report")
    nex=a.nex.resolve(strict=True);rustc=shutil.which("rustc")
    if rustc is None:raise SystemExit("rustc required")
    def git(*args):return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()
    head=git("rev-parse","HEAD")
    if git("status","--porcelain","--untracked-files=no"):raise ValueError("tracked checkout dirty")
    paths=(ENTRY,RUST,Path(__file__).resolve(),ROOT/"lib/neural_identity_moments.nex",
           ROOT/"lib/neural_identity_correspondence.nex",ROOT/"tests/nex_rust_video_identity_benchmark.py",
           ROOT/"tests/neural_identity_correspondence_check.py",ROOT/"tests/nex_video_runtime_attribution.py")
    report=dict(schema="nex-video-identity-resident/1",head=head,platform=platform.platform(),
                machine=platform.machine(),affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
                scope="internal monotonic wall time, warmed complete objective with fresh gradient and checksum; not isolated arithmetic or full video generation",
                thread_policy="GOMAXPROCS=1; Rust single-thread",rust_flags=FLAGS,
                nex_sha256=digest(nex),nex_version=run([str(nex),"version"],ROOT)[1].strip(),
                rust_version=run([rustc,"-Vv"],ROOT)[1].strip(),
                source_sha256={str(x.relative_to(ROOT)):digest(x) for x in paths},cases=[])
    with tempfile.TemporaryDirectory(prefix="nex-resident-") as tmp:
        work=Path(tmp);rb=work/"identity-rust";bc=work/"identity.nxb"
        run([rustc,"--edition=2021",*FLAGS,str(RUST),"-o",str(rb)],work)
        run([str(nex),"build",str(ENTRY),"-o",str(bc)],work)
        report["rust_binary_sha256"]=digest(rb);report["bytecode_sha256"]=digest(bc)
        for f,k,repeats,mode in (CASES[:2] if a.quick else CASES):
            args=list(map(str,(f,k,repeats,mode)));want=expected(f,k,repeats,mode)
            commands={name:([str(nex),"exec",str(bc)] if name.startswith("nex") else [str(rb)])+
                      args+[str(int(name.endswith("moments")))] for name in NAMES}
            if f==7:
                for algorithm in ("0","1"):
                    wall,raw=run([str(nex),"interpret-bc",str(bc),*args,algorithm],work)
                    validate(raw,want,wall)
            row=dict(frames=f,tracks=k,repeats=repeats,mode=mode,counts=want["counts"],
                     verified_fields=len(want["grad"])+8,**compare(commands,want,work,a.trials,repeats))
            report["cases"].append(row);print(json.dumps(row,allow_nan=False),flush=True)
        assert digest(rb)==report["rust_binary_sha256"] and digest(bc)==report["bytecode_sha256"]
    assert git("rev-parse","HEAD")==head and not git("status","--porcelain","--untracked-files=no")
    assert digest(nex)==report["nex_sha256"]
    with a.out.open("x") as fp:json.dump(report,fp,indent=2,allow_nan=False);fp.write("\n")
if __name__=="__main__":main()
