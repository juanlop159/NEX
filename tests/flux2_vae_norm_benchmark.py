"""Paired process-wall benchmark for fused versus separated VAE normalization."""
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
from flux2_vae_check import near,parse_rgb
from flux2_vae_oracle import groupnorm,silu

ROOT=Path(__file__).resolve().parents[1]
ENTRY=ROOT/"tools/creator_flux2_norm_bench.nex"
CASES=((8,8,16,13,4),(16,16,32,31,8))
ENV=dict(os.environ,NEX_NO_UPDATE="1",GOMAXPROCS="1")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def expected(h,w,c,tile,groups,repeats):
    n=h*w*c
    x=[((i*13)%37-18)/16 for i in range(n)]
    gain=[1+((i*7)%13-6)/16 for i in range(c)]
    bias=[((i*11)%17-8)/32 for i in range(c)]
    values=silu(groupnorm(x,h,w,c,groups,gain,bias))
    checksum=0.
    for r in range(repeats):checksum+=values[(r*17)%n]
    return [checksum]+values

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("nex",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--trials",type=int,default=3)
    a=p.parse_args();assert 3<=a.trials<=9 and not a.out.exists()
    exe=a.nex.resolve(strict=True)
    sources=[ENTRY,ROOT/"lib/flux2_vae_tiles.nex",ROOT/"tests/flux2_vae_oracle.py",Path(__file__).resolve()]
    report=dict(schema="nex-flux2-norm-bench/1",scope="process wall time including startup, construction, normalization, activation and output; not isolated kernel timing or RSS",
                platform=platform.platform(),machine=platform.machine(),logical_cpus=os.cpu_count(),
                nex_sha256=sha(exe),nex_version=subprocess.check_output([str(exe),"version"],text=True,env=ENV).strip(),
                thread_policy="GOMAXPROCS=1; no CPU affinity guarantee",
                source_sha256={str(s.relative_to(ROOT)):sha(s) for s in sources},cases=[])
    with tempfile.TemporaryDirectory() as tmp:
        for shape in CASES:
            for repeats in (1,4):
                want=expected(*shape,repeats)
                def run(mode):
                    cmd=[str(exe),"run",str(ENTRY),*map(str,(*shape,mode,repeats))]
                    start=time.perf_counter()
                    proc=subprocess.run(cmd,cwd=tmp,capture_output=True,env=ENV,timeout=120)
                    elapsed=time.perf_counter()-start
                    y=parse_rgb(proc,"NEX-FLUX2-NORM-BENCH/1")
                    err=near(y,want)
                    assert len(y)==len(want) and all(math.isfinite(v) for v in y)
                    return elapsed,y,err
                warm=[run(mode) for mode in (0,1)]
                assert warm[0][1]==warm[1][1]
                times=[[],[]];errors=[0.,0.]
                for trial in range(a.trials):
                    order=(0,1) if trial%2==0 else (1,0);results={}
                    for mode in order:
                        elapsed,y,err=run(mode);times[mode].append(elapsed)
                        errors[mode]=max(errors[mode],err);results[mode]=y
                    assert results[0]==results[1]
                med=[statistics.median(t) for t in times]
                row=dict(shape=shape,repeats=repeats,verified_components=len(want),seconds={"separated":times[0],"fused":times[1]},
                         median_seconds={"separated":med[0],"fused":med[1]},separated_over_fused=med[0]/med[1],
                         max_abs_error={"separated":errors[0],"fused":errors[1]})
                report["cases"].append(row);print(json.dumps(row,allow_nan=False),flush=True)
    with a.out.open("x") as fp:json.dump(report,fp,indent=2,allow_nan=False);fp.write("\n")

if __name__=="__main__":main()
