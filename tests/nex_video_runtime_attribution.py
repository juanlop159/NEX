"""Separate source compilation/import cost from cached bytecode execution.

This is process wall time, not isolated kernel time; all payloads are checked.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from nex_rust_video_identity_benchmark import (ROOT,ENTRY,RUST,ENV,FLAGS,digest,expected,validate_payload)

LEAN=ROOT/"tools/creator_video_identity_lean_bench.nex"
CASES=((7,8,1,0),(7,8,4,1),(32,32,1,1),(32,32,4,1),(64,32,8,1))

def run(cmd,cwd,timeout=300):
    start=time.perf_counter()
    q=subprocess.run(cmd,cwd=cwd,env=ENV,capture_output=True,text=True,timeout=timeout)
    elapsed=time.perf_counter()-start
    if q.returncode!=0:raise RuntimeError(str(cmd[:3])+"\n"+q.stderr[-8192:])
    return elapsed,q.stdout

def paired(commands,want,work,trials):
    names=list(commands)
    samples={n:[] for n in names}
    errors={n:{} for n in names}
    # Every route must pass before accepting timings.
    for n in names:
        _,raw=run(commands[n],work);validate_payload(raw,want)
    for t in range(trials):
        order=names[t%len(names):]+names[:t%len(names)]
        if t%2:order=order[::-1]
        for n in order:
            dt,raw=run(commands[n],work)
            errs=validate_payload(raw,want)
            samples[n].append(dt)
            for k,v in errs.items():errors[n][k]=max(v,errors[n].get(k,0.))
    med={n:statistics.median(v) for n,v in samples.items()}
    return dict(seconds=samples,medians=med,max_abs_error=errors,
                source_over_cached=med["source_full"]/med["bytecode_full"],
                full_over_lean_source=med["source_full"]/med["source_lean"],
                cached_lean_over_rust=med["bytecode_lean"]/med["rust"])

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("nex",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--trials",type=int,default=5);p.add_argument("--quick",action="store_true")
    a=p.parse_args()
    if not 3<=a.trials<=15 or a.out.exists():raise ValueError("invalid trials or existing report")
    nex=a.nex.resolve(strict=True);rustc=shutil.which("rustc")
    if rustc is None:raise SystemExit("rustc required")
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    if subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=ROOT,text=True).strip():
        raise ValueError("tracked checkout dirty")
    affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None
    report=dict(schema="nex-video-runtime-attribution/1",head=head,platform=platform.platform(),
                machine=platform.machine(),affinity=affinity,thread_policy="GOMAXPROCS=1; Rust single-thread",
                scope="process wall times; cached route includes bytecode decoding and checks, launch, fixture, computation and JSON",
                nex_version=run([str(nex),"version"],ROOT)[1].strip(),
                rust_version=run([rustc,"-Vv"],ROOT)[1].strip(),rust_flags=FLAGS,
                nex_sha256=digest(nex),source_sha256={str(x.relative_to(ROOT)):digest(x) for x in
                    (ENTRY,LEAN,RUST,Path(__file__).resolve(),ROOT/"lib/neural_identity_correspondence.nex",
                     ROOT/"tests/nex_rust_video_identity_benchmark.py")},builds={},cases=[])
    with tempfile.TemporaryDirectory(prefix="nex-attribution-") as tmp:
        work=Path(tmp);rb=work/"rust-identity"
        dt,_=run([rustc,"--edition=2021",*FLAGS,str(RUST),"-o",str(rb)],work)
        report["builds"]["rust"]=dict(seconds=dt,sha256=digest(rb),bytes=rb.stat().st_size)
        bc={}
        for name,src in (("full",ENTRY),("lean",LEAN)):
            dest=work/(name+".nxb");bc[name]=dest
            dt,_=run([str(nex),"build",str(src),"-o",str(dest)],work)
            report["builds"][name]=dict(seconds=dt,sha256=digest(dest),bytes=dest.stat().st_size)
        for f,k,repeats,mode in (CASES[:2] if a.quick else CASES):
            args=list(map(str,(f,k,repeats,mode)));want=expected(f,k,repeats,mode)
            commands={"source_full":[str(nex),"run",str(ENTRY),*args],
                      "source_lean":[str(nex),"run",str(LEAN),*args],
                      "bytecode_full":[str(nex),"exec",str(bc["full"]),*args],
                      "bytecode_lean":[str(nex),"exec",str(bc["lean"]),*args],
                      "rust":[str(rb),*args]}
            # Independently verify the precompiled reference VM on small cases.
            if f==7:
                for name in bc:
                    _,raw=run([str(nex),"interpret-bc",str(bc[name]),*args],work)
                    validate_payload(raw,want)
            row=dict(frames=f,tracks=k,repeats=repeats,mode=mode,counts=want["counts"],
                     verified_fields=len(want["grad"])+8,**paired(commands,want,work,a.trials))
            report["cases"].append(row);print(json.dumps(row,allow_nan=False),flush=True)
        for name,dest in bc.items():
            assert digest(dest)==report["builds"][name]["sha256"]
    assert digest(nex)==report["nex_sha256"]
    assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()==head
    assert not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=ROOT,text=True).strip()
    with a.out.open("x") as fp:json.dump(report,fp,indent=2,allow_nan=False);fp.write("\n")
if __name__=="__main__":main()
