"""Independent paired benchmark for the narrow scalar NEX prevalidated dispatch."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
ENTRY=ROOT/"tools/creator_flux2_prechecked_bench.nex"
ENV=dict(os.environ,NEX_NO_UPDATE="1",GOMAXPROCS="1")

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("nex",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();exe=a.nex.resolve(strict=True)
    if a.out.exists():raise FileExistsError(a.out)
    report=dict(schema="nex-flux2-prechecked-benchmark/1",platform=platform.platform(),
        machine=platform.machine(),affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
        thread_policy="GOMAXPROCS=1",scope="internal warmed narrow GEMM, already validated inputs, checked versus prechecked; includes allocations",
        nex_sha256=digest(exe),source_sha256={str(f.relative_to(ROOT)):digest(f) for f in
            (ENTRY,ROOT/"lib/flux2_narrow_gemm.nex",ROOT/"lib/tensor.nex")},cases=[])
    with tempfile.TemporaryDirectory(prefix="nex-narrow-bench-") as tmp:
        bc=Path(tmp)/"narrow.nxb"
        subprocess.run([str(exe),"build",str(ENTRY),"-o",str(bc)],check=True,cwd=tmp,env=ENV,timeout=180)
        report["bytecode_sha256"]=digest(bc)
        for n in range(1,5):
            m,k,repeats=32,288,8
            x=[((i*17)%53-26)/32+math.sin(i+1)*.001 for i in range(m*k)]
            w=[((i*13)%47-23)/64 for i in range(k*n)]
            want=[sum(x[i*k+t]*w[t*n+j] for t in range(k)) for i in range(m) for j in range(n)]
            expected=sum(want[(i*17)%len(want)] for i in range(repeats))
            samples={0:[],1:[]};worst=0.
            for trial in range(3):
                for mode in ((0,1) if trial%2==0 else (1,0)):
                    start=time.perf_counter()
                    q=subprocess.run([str(exe),"exec",str(bc),*map(str,(m,k,n,repeats,mode))],
                                     cwd=tmp,env=ENV,capture_output=True,text=True,timeout=180)
                    wall=time.perf_counter()-start
                    assert q.returncode==0,q.stderr
                    lines=q.stdout.strip().splitlines()
                    assert len(lines)==5 and lines[0]=="NEX-FLUX2-PRECHECKED-BENCH/1" and lines[-1]=="END NEX-FLUX2-PRECHECKED-BENCH/1"
                    elapsed=float(lines[1]);cs=float(lines[2]);y=list(map(float,lines[3].strip("[]").split()))
                    assert 0<elapsed<=wall and len(y)==len(want)
                    assert abs(cs-expected)<=1e-9*(1+abs(expected))
                    assert all(abs(v-z)<=1e-9*(1+abs(z)) for v,z in zip(y,want))
                    worst=max(worst,max(abs(v-z) for v,z in zip(y,want)))
                    samples[mode].append(elapsed)
            row=dict(m=m,k=k,n=n,repeats=repeats,samples=samples,checked=statistics.median(samples[0]),
                     prechecked=statistics.median(samples[1]),max_abs_error=worst)
            row["speedup"]=row["checked"]/row["prechecked"];report["cases"].append(row)
            print(json.dumps(row,allow_nan=False),flush=True)
        assert digest(bc)==report["bytecode_sha256"]
    assert digest(exe)==report["nex_sha256"]
    with a.out.open("x") as f:json.dump(report,f,indent=2,allow_nan=False);f.write("\n")
if __name__=="__main__":main()
