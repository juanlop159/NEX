#!/usr/bin/env python3
"""Paired, same-runner real-weight A/B benchmark against a frozen baseline."""
import argparse
import hashlib
import json
import math
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
from taesd_check import ROOT, SHA, measured
from nexvm_native import png_pixels

BASELINE="63e2d3b51afdc2d30428c3264505d8ece92f7b75"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def revision(root):
    return subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=pathlib.Path,required=True)
    parser.add_argument("--baseline",type=pathlib.Path,required=True)
    parser.add_argument("--target",choices=("linux-amd64","darwin-arm64"),required=True)
    parser.add_argument("--pairs",type=int,default=3)
    parser.add_argument("--report",type=pathlib.Path,required=True)
    a=parser.parse_args()
    assert 3<=a.pairs<=10 and not a.report.exists()
    base=a.baseline.resolve(); weights=a.weights.resolve()
    assert revision(base)==BASELINE and sha(weights)==SHA
    roots={"baseline":base,"candidate":ROOT}
    versions={}
    for name,root in roots.items():
        exe=root/"bin"/("nex-"+a.target)
        src=root/"tests"/"image_external"/"taesd_decode.nex"
        assert exe.is_file() and src.is_file()
        versions[name]={"commit":revision(root),"binary_sha256":sha(exe),
                        "command":[str(exe),"run",str(src)]}
    samples=[]
    warmup=[]
    with tempfile.TemporaryDirectory(prefix="nex-taesd-ab-") as tmp:
        work=pathlib.Path(tmp)
        (work/"taesd_decoder.safetensors").write_bytes(weights.read_bytes())
        refcmd=[sys.executable,str(ROOT/"tests"/"taesd_check.py"),"--weights",str(weights),"--reference"]
        ref,refstats=measured(refcmd,work,1800)
        want=json.loads(ref); assert len(want)==192 and all(map(math.isfinite,want))
        expected=bytes(math.floor(255*max(0,min(1,v))+.5) for v in want)
        def run(name):
            png=work/"taesd-preview.png"
            png.unlink(missing_ok=True)
            output,stats=measured(versions[name]["command"],work,1800)
            lines=output.splitlines()
            assert lines[-1]=="PASS TAESD decoder",(name,lines[-1:])
            values=list(map(float,lines[:-1]))
            assert len(values)==192 and all(map(math.isfinite,values))
            diff=[x-y for x,y in zip(values,want)]
            assert all(math.isclose(x,y,rel_tol=1e-8,abs_tol=1e-8) for x,y in zip(values,want)),(name,max(map(abs,diff)))
            assert png_pixels(png.read_bytes())==(8,8,expected),name
            return dict(stats,engine=name,max_abs_error=max(map(abs,diff)),
                        rmse=math.sqrt(math.fsum(d*d for d in diff)/192),png_exact=True)
        # Warm file caches equally; these are still independent cold processes.
        for name in ("baseline","candidate"): warmup.append(run(name))
        for i in range(a.pairs):
            order=("baseline","candidate") if i%2==0 else ("candidate","baseline")
            pair={name:run(name) for name in order}
            samples.append({"pair":i,"order":order,"results":pair,
                            "baseline_over_candidate_time":pair["baseline"]["wall_seconds"]/pair["candidate"]["wall_seconds"]})
    summary={}
    for name in versions:
        s=[p["results"][name] for p in samples]
        summary[name]={"median_seconds":statistics.median(r["wall_seconds"] for r in s),
                       "max_peak_rss_bytes":max(r["peak_rss_bytes"] for r in s)}
    report={"schema":"nex-taesd-paired/1","checkpoint_sha256":SHA,
            "platform":platform.platform(),"machine":platform.machine(),"target":a.target,
            "versions":versions,"reference":refstats,"warmup":warmup,
            "pairs":samples,"summary":summary,
            "median_paired_speedup":statistics.median(p["baseline_over_candidate_time"] for p in samples),
            "scope":"same runner, alternating order, fresh processes after file-cache warm-up; correctness required, no visual quality metric"}
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
