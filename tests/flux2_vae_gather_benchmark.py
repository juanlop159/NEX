"""Paired, warmed scalar and copied-window timings with an independent oracle."""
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

from flux2_vae_check import parse_rgb
from flux2_vae_gather_check import ENV,GATHER,ROOT,TAG,call,oracle

# Separate window shape, scale, channel size and tile alignment.
# Each tuple ends in the number of timed calls per sample.
CASES=(
    (16,32,32,3,1,32,160,32,0,16),
    (16,16,32,3,2,32,160,32,0,16),
    (5,17,16,3,1,7,13,41,0,32),
    (5,17,16,1,2,7,13,41,0,64),
    (8,16,128,3,1,31,10,64,0,3),
    (8,16,128,3,2,31,10,64,0,3),
    (3,5,512,3,2,4,9,21,0,2),
)

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("nex",type=Path);p.add_argument("--out",type=Path,required=True)
    args=p.parse_args();exe=args.nex.resolve(strict=True)
    if args.out.exists():raise FileExistsError(args.out)
    report=dict(schema="nex-flux2-gather-benchmark/1",platform=platform.platform(),
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
        thread_policy="GOMAXPROCS=1",nex_sha256=digest(exe),
        scope="warmed NEX gather calls including allocation and sampled checksum",
        source_sha256={str(f.relative_to(ROOT)):digest(f) for f in
            (GATHER,ROOT/"lib/flux2_vae_conv.nex",Path(__file__).resolve())},cases=[])
    with tempfile.TemporaryDirectory() as tmp:
        bc=Path(tmp)/"gather.nxb"
        subprocess.run([str(exe),"build",str(GATHER),"-o",str(bc)],check=True,
                       cwd=tmp,env=ENV,timeout=180,stdout=subprocess.DEVNULL)
        report["bytecode_sha256"]=digest(bc)
        for case in CASES:
            repeats=case[-1];want=oracle(case[:-1])
            # Validate every position against the independently padded image
            # outside the timer, even for shapes absent from the small suite.
            assert parse_rgb(call(exe,"exec",bc,(*case[:-1],0,0),tmp),TAG)==want,case
            checksum=sum(want[(i*101)%len(want)] for i in range(repeats))
            samples={0:[],1:[]}
            for order in ((0,1),(1,0),(0,1),(1,0)):
                for mode in order:
                    start=time.perf_counter()
                    q=call(exe,"exec",bc,(*case,mode),tmp)
                    wall=time.perf_counter()-start
                    assert q.returncode==0,q.stderr
                    lines=q.stdout.decode().strip().splitlines()
                    assert len(lines)==4 and lines[0]==TAG and lines[-1]=="END "+TAG
                    elapsed=float(lines[1])
                    assert math.isfinite(elapsed) and 0<elapsed<=wall and float(lines[2])==checksum
                    samples[mode].append(elapsed)
            row=dict(case=case,scalar_s=samples[0],reuse_s=samples[1],
                     speedup=statistics.median(samples[0])/statistics.median(samples[1]))
            print(json.dumps(row,allow_nan=False),flush=True)
            report["cases"].append(row)
        assert digest(bc)==report["bytecode_sha256"]
    assert digest(exe)==report["nex_sha256"]
    with args.out.open("x") as f:json.dump(report,f,indent=2,allow_nan=False);f.write("\n")

if __name__=="__main__":main()
