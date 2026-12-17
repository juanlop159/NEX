"""Amortized native GEMM process-wall benchmark, with independent output verification."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
ROOT=Path(__file__).resolve().parents[1]
SHAPES=((16,128,32),(32,768,128),(32,2560,128),(64,1024,256))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def oracle(shape,exact):
    m,k,n=shape;da,db=(8,16) if exact else (7,19)
    a=[((i*13)%31-15)/da for i in range(m*k)]
    b=[((i*17)%37-18)/db for i in range(k*n)]
    return [math.fsum(a[i*k+t]*b[t*n+j] for t in range(k)) for i in range(m) for j in range(n)]

def execute(cmd,want,repeats,exact):
    start=time.perf_counter()
    proc=subprocess.run(cmd,capture_output=True,text=True,env=dict(os.environ,NEX_NO_UPDATE="1",GOMAXPROCS="1"),timeout=120)
    elapsed=time.perf_counter()-start
    if proc.returncode:raise RuntimeError(proc.stderr)
    lines=proc.stdout.splitlines()
    assert len(lines)==4 and lines[0]=="NEX-CPU-GEMM-BATCH/1" and lines[-1]=="END NEX-CPU-GEMM-BATCH/1"
    check=float(lines[1]);got=[float(x) for x in lines[2][1:-1].split()]
    assert len(got)==len(want) and all(math.isfinite(x) for x in got) and math.isfinite(check)
    expected=sum(want[(i*17)%len(want)] for i in range(repeats))
    err=max(abs(x-y) for x,y in zip(got,want));checksum_error=abs(check-expected)
    assert err<=(0 if exact else 1e-10) and checksum_error<=(0 if exact else repeats*1e-10)
    return elapsed,err,checksum_error

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser();p.add_argument("nex",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--trials",type=int,default=3);p.add_argument("--repeats",type=int,default=8)
    p.add_argument("--quick",action="store_true");p.add_argument("--nex-only",action="store_true");a=p.parse_args()
    assert 3<=a.trials<=15 and 2<=a.repeats<=32 and not a.out.exists()
    nex=a.nex.resolve(strict=True);entry=ROOT/"tools/creator_cpu_gemm_batch.nex";source=ROOT/"tests/rust/gemm_batch.rs"
    rustc=None if a.nex_only else shutil.which("rustc")
    if rustc is None and not a.nex_only:raise SystemExit("rustc required; --nex-only emits no comparative ratio")
    report=dict(schema="nex-rust-cpu-gemm-batch/1",scope="amortized process wall time, not isolated kernel timing or image/video performance",platform=platform.platform(),machine=platform.machine(),logical_cpus=os.cpu_count(),thread_policy="GOMAXPROCS=1; Rust single-thread",nex_version=subprocess.check_output([str(nex),"version"],text=True,env=dict(os.environ,NEX_NO_UPDATE="1")).strip(),nex_sha256=digest(nex),nex_entry_sha256=digest(entry),tensor_source_sha256=digest(ROOT/"lib/tensor.nex"),rust_source_sha256=digest(source),rust_version=None,rust_flags=["-C","opt-level=3","-C","target-cpu=native"],cases=[])
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/"rust-gemm-batch"
        if rustc:
            report["rust_version"]=subprocess.check_output([rustc,"-Vv"],text=True).strip()
            subprocess.run([rustc,str(source),*report["rust_flags"],"-o",str(exe)],check=True,timeout=120)
            report["rust_binary_sha256"]=digest(exe)
        for shape in (SHAPES[:2] if a.quick else SHAPES):
            for exact in (0,1):
                want=oracle(shape,exact)
                for repeats in (1,a.repeats):
                    args=list(map(str,(*shape,exact,repeats)))
                    commands={"nex":[str(nex),"run",str(entry),*args]}
                    if rustc:commands["rust"]=[str(exe),*args]
                    times={name:[] for name in commands};errors={name:0. for name in commands};checks=dict(errors)
                    for name,cmd in commands.items():execute(cmd,want,repeats,exact)
                    for trial in range(a.trials):
                        names=list(commands)
                        if trial%2:names.reverse()
                        for name in names:
                            elapsed,err,checksum=execute(commands[name],want,repeats,exact)
                            times[name].append(elapsed);errors[name]=max(errors[name],err);checks[name]=max(checks[name],checksum)
                    med={name:statistics.median(t) for name,t in times.items()}
                    row=dict(shape=shape,exact=bool(exact),repeats=repeats,logical_macs=math.prod(shape)*repeats,seconds=times,median_seconds=med,amortized_seconds={name:t/repeats for name,t in med.items()},max_abs_error=errors,max_checksum_error=checks,rust_over_nex=None if not rustc else med["rust"]/med["nex"])
                    report["cases"].append(row);print(json.dumps(row),flush=True)
    with a.out.open("x") as f:json.dump(report,f,indent=2,allow_nan=False);f.write("\n")
if __name__=="__main__":main()
