#!/usr/bin/env python3
"""Equal-workload paired cache benchmark: two decodes per fresh process."""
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

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=pathlib.Path,required=True)
    p.add_argument("--nex",type=pathlib.Path,required=True)
    p.add_argument("--pairs",type=int,default=3)
    p.add_argument("--report",type=pathlib.Path,required=True)
    p.add_argument("--timeout",type=int,default=900)
    a=p.parse_args()
    assert 3<=a.pairs<=10 and 1<=a.timeout<=1800 and not a.report.exists()
    weights=a.weights.resolve(); exe=a.nex.resolve()
    raw=weights.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SHA and exe.is_file()
    source=ROOT/"tests"/"image_external"/"taesd_cache_pair.nex"
    pairs=[]
    with tempfile.TemporaryDirectory(prefix="nex-cache-paired-") as tmp:
        work=pathlib.Path(tmp)
        (work/"taesd_decoder.safetensors").write_bytes(raw)
        refcmd=[sys.executable,str(ROOT/"tests"/"taesd_check.py"),"--weights",str(weights),"--reference"]
        ref,refstats=measured(refcmd,work,a.timeout)
        want=json.loads(ref); assert len(want)==192 and all(map(math.isfinite,want))
        expected=bytes(math.floor(255*max(0,min(1,v))+.5) for v in want)
        # Independently read Safetensors header length, not NEX cache counters.
        payload_bytes=len(raw)-8-int.from_bytes(raw[:8],"little")
        assert payload_bytes>0
        reference_values=None
        def run(policy):
            nonlocal reference_values
            png=work/"taesd-preview.png"; png.unlink(missing_ok=True)
            cmd=[str(exe),"run",str(source),"1" if policy=="lru" else "0"]
            out,stats=measured(cmd,work,a.timeout)
            lines=out.splitlines()
            assert len(lines)==199 and lines[-1]=="PASS TAESD cache paired decoder",(policy,lines[-1:])
            values=list(map(float,lines[:192])); assert all(map(math.isfinite,values))
            diff=[x-y for x,y in zip(values,want)]
            assert all(math.isclose(x,y,rel_tol=1e-8,abs_tol=1e-8) for x,y in zip(values,want)),(policy,max(map(abs,diff)))
            assert png_pixels(png.read_bytes())==(8,8,expected)
            if reference_values is None: reference_values=values
            else: assert reference_values==values,(policy,"cache changed output")
            counters=list(map(float,lines[192:198]))
            expected_counters=[payload_bytes,67,67,0,payload_bytes,0] if policy=="lru" else [0,0,134,0,2*payload_bytes,134]
            assert counters==expected_counters,(policy,counters,expected_counters)
            return dict(stats,policy=policy,decodes=2,max_abs_error=max(map(abs,diff)),
                        rmse=math.sqrt(math.fsum(d*d for d in diff)/192),png_exact=True,
                        cache_stats=dict(zip(("resident_bytes","hits","misses","evictions","bytes_read","bypasses"),expected_counters)))
        warmup=[run("no_retention"),run("lru")]
        for i in range(a.pairs):
            order=("no_retention","lru") if i%2==0 else ("lru","no_retention")
            result={policy:run(policy) for policy in order}
            pairs.append({"order":order,"results":result,
                          "no_retention_over_lru":result["no_retention"]["wall_seconds"]/result["lru"]["wall_seconds"]})
    summary={}
    for policy in ("no_retention","lru"):
        runs=[pair["results"][policy] for pair in pairs]
        summary[policy]={"median_seconds":statistics.median(r["wall_seconds"] for r in runs),
                         "max_peak_rss_bytes":max(r["peak_rss_bytes"] for r in runs)}
    report={"schema":"nex-taesd-cache-paired/1",
            "source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
            "binary_sha256":hashlib.sha256(exe.read_bytes()).hexdigest(),
            "checkpoint_sha256":SHA,"platform":platform.platform(),"machine":platform.machine(),
            "checkpoint_payload_bytes":payload_bytes,"reference":refstats,"warmup":warmup,
            "pairs":pairs,"summary":summary,
            "median_paired_speedup":statistics.median(p["no_retention_over_lru"] for p in pairs),
            "scope":"two identical decodes per policy, same hosted executable and decoder graph, warm OS file cache, fresh processes; logical tensor requests, not physical disk I/O"}
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
