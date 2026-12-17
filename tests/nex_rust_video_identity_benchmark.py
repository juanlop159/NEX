"""Validated process-wall comparison of the full annotated video identity objective."""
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
from neural_identity_correspondence_check import oracle

ROOT=Path(__file__).resolve().parents[1]
ENTRY=ROOT/"tools/creator_video_identity_bench.nex"
RUST=ROOT/"tests/rust/video_identity.rs"
ENV=dict(os.environ,NEX_NO_UPDATE="1",GOMAXPROCS="1")
FLAGS=["-C","opt-level=3","-C","target-cpu=native"]
SHAPES=((7,8),(16,16),(32,32))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def expected(f,k,repeats,mode):
    n=f*192
    tracks=[(i+3*t)%64 if t==0 or t==f-1 or (t>1 and (mode==1 or (t+i)%3==0)) else -1
            for i in range(k) for t in range(f)]
    target=[(i*19%101-50)/64 for i in range(n)]
    pred=[x+(i*11%29-14)/128 for i,x in enumerate(target)]
    m,g,counts,distinct=oracle(pred,target,tracks,f,8,8,(.5,.75,1.25))
    checksum=g[0]+m[0]
    for i in range(1,repeats):
        checksum=checksum+g[i*17%n]+m[i%3]
    return dict(metrics=m,grad=g,counts=counts,distinct=distinct,checksum=checksum)

def unique_object(items):
    out={}
    for key,value in items:
        if key in out:raise ValueError("duplicate JSON key: "+key)
        out[key]=value
    return out

def reject_constant(value):
    raise ValueError("non-finite JSON constant: "+value)

def validate_payload(raw,want):
    got=json.loads(raw,object_pairs_hook=unique_object,parse_constant=reject_constant)
    assert isinstance(got,dict)
    assert set(got)==set(want)|{"schema"} and got["schema"]=="nex-video-identity-bench/1"
    assert isinstance(got["counts"],list) and all(type(x) is int for x in got["counts"])
    assert got["counts"]==want["counts"]
    errors={}
    for key in ("metrics","grad","distinct","checksum"):
        a=got[key] if isinstance(want[key],list) else [got[key]]
        b=want[key] if isinstance(want[key],list) else [want[key]]
        assert isinstance(a,list) and len(a)==len(b)
        for x,y in zip(a,b):
            assert type(x) in (float,int) and math.isfinite(x) and abs(x-y)<=1e-10*(1+abs(y)),(key,x,y)
        errors[key]=max(abs(x-y) for x,y in zip(a,b))
    return errors

def execute(cmd,want):
    start=time.perf_counter()
    proc=subprocess.run(cmd,cwd=ROOT,env=ENV,capture_output=True,text=True,timeout=180)
    elapsed=time.perf_counter()-start
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    return elapsed,validate_payload(proc.stdout,want)

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("nex",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--trials",type=int,default=3)
    p.add_argument("--quick",action="store_true")
    a=p.parse_args()
    assert 3<=a.trials<=15 and not a.out.exists()
    nex=a.nex.resolve(strict=True)
    rustc=shutil.which("rustc")
    if rustc is None:raise SystemExit("rustc required for comparison")
    sources=[ENTRY,RUST,Path(__file__).resolve(),ROOT/"lib/neural_identity_correspondence.nex",
             ROOT/"tests/neural_identity_correspondence_check.py",ROOT/"tests/film_test_io.py"]
    report=dict(schema="nex-rust-video-identity/1",scope="single-process wall time including startup, fixture construction, full objective, and JSON output; not isolated kernel or video generation",
                platform=platform.platform(),machine=platform.machine(),logical_cpus=os.cpu_count(),
                thread_policy="GOMAXPROCS=1; single-thread Rust; no affinity guarantee",rust_flags=FLAGS,
                nex_version=subprocess.check_output([str(nex),"version"],env=ENV,text=True).strip(),
                rust_version=subprocess.check_output([rustc,"-Vv"],text=True).strip(),nex_sha256=digest(nex),
                source_sha256={str(x.relative_to(ROOT)):digest(x) for x in sources},cases=[])
    with tempfile.TemporaryDirectory() as tmp:
        binary=Path(tmp)/"identity-rust"
        subprocess.run([rustc,"--edition=2021",*FLAGS,str(RUST),"-o",str(binary)],check=True,timeout=120)
        report["rust_binary_sha256"]=digest(binary)
        for f,k in (SHAPES[:1] if a.quick else SHAPES):
            for mode in (0,1):
                for repeats in (1,4):
                    args=list(map(str,(f,k,repeats,mode)))
                    want=expected(f,k,repeats,mode)
                    commands={"nex":[str(nex),"run",str(ENTRY),*args],"rust":[str(binary),*args]}
                    samples={name:[] for name in commands}
                    errors={name:{} for name in commands}
                    for cmd in commands.values():execute(cmd,want)
                    for trial in range(a.trials):
                        names=list(commands)
                        if trial%2:names.reverse()
                        for name in names:
                            elapsed,errs=execute(commands[name],want)
                            samples[name].append(elapsed)
                            for key,value in errs.items():errors[name][key]=max(errors[name].get(key,0.),value)
                    med={name:statistics.median(times) for name,times in samples.items()}
                    row=dict(frames=f,tracks=k,mode=mode,repeats=repeats,counts=want["counts"],
                             verified_scalars=len(want["grad"])+8,seconds=samples,median_seconds=med,
                             amortized_seconds={name:t/repeats for name,t in med.items()},
                             rust_over_nex=med["rust"]/med["nex"],max_abs_error=errors)
                    report["cases"].append(row)
                    print(json.dumps(row,allow_nan=False),flush=True)
    with a.out.open("x") as fp:
        json.dump(report,fp,indent=2,allow_nan=False);fp.write("\n")

if __name__=="__main__":main()
