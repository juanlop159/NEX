#!/usr/bin/env python3
"""Paired end-to-end A/B of U-Net linear dispatch on one fixed frame.
Both routes run actual NEX inference, identical instrumentation and weights.
No performance conclusion is admitted unless decoded RGB matches exactly.
"""
import argparse
import json
import math
import pathlib
import statistics
import subprocess
import sys
from sd15_transition_render import sha
from nexvm_native import png_pixels
from render_process import RSS_SCOPE

PROFILE=pathlib.Path(__file__).with_name("sd15_render_profile.py").resolve()

def compare(reference,candidate,cache_bytes=0):
    for r in (reference,candidate):
        assert r.get("schema")=="nex-render-profile/2"
        assert r.get("peak_rss_scope")==RSS_SCOPE
        assert type(r.get("peak_rss_bytes")) is int and r["peak_rss_bytes"]>0
    for field in ("source_commit","binary_sha256","weights","platform","frame"):
        assert reference[field]==candidate[field],field
    assert reference["status"]==candidate["status"]=="profiled"
    rj=dict(reference["job"]); cj=dict(candidate["job"])
    if cache_bytes:
        assert rj.pop("weight_cache_bytes",0)==0
        assert cj.pop("weight_cache_bytes",0)==cache_bytes and rj==cj
        assert "weight_cache" not in reference
        stats=candidate["weight_cache"]
        assert 0<=stats["logical_bytes"]<=cache_bytes
    else:
        assert rj.pop("linear_policy",0)==0 and cj.pop("linear_policy",0)==1 and rj==cj
    for field in ("wall_seconds","unet_seconds"):
        assert all(math.isfinite(r[field]) and r[field]>0 for r in (reference,candidate))
    return dict(wall_ratio=reference["wall_seconds"]/candidate["wall_seconds"],
                unet_ratio=reference["unet_seconds"]/candidate["unet_seconds"],
                rss_ratio=candidate["peak_rss_bytes"]/reference["peak_rss_bytes"],
                rss_delta_bytes=candidate["peak_rss_bytes"]-reference["peak_rss_bytes"])

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("nex","clip","unet","decoder","job","out"):
        ap.add_argument("--"+k,type=pathlib.Path,required=True)
    ap.add_argument("--frame",type=int,default=0)
    ap.add_argument("--pairs",type=int,choices=range(1,6),default=1)
    ap.add_argument("--timeout",type=int,default=14400)
    ap.add_argument("--weight-cache-bytes",type=int,default=0,help="compare cache off/on instead of linear policy; keep linear policy fixed")
    a=ap.parse_args()
    assert 0<=a.weight_cache_bytes<=268435456
    assert a.timeout>0 and a.job.stat().st_size<=65536
    def unique(items):
        d={}
        for k,v in items:
            assert k not in d,"duplicate job key"
            d[k]=v
        return d
    job=json.loads(a.job.read_bytes(),object_pairs_hook=unique)
    assert isinstance(job,dict)
    if a.weight_cache_bytes:
        assert job.get("weight_cache_bytes",0)==0 and job.get("linear_policy",0) in (0,1)
    else:
        assert job.get("linear_policy",0)==0
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    files=[]
    for policy in (0,1):
        variant=dict(job)
        if a.weight_cache_bytes:
            variant["weight_cache_bytes"]=policy*a.weight_cache_bytes
        else:
            variant["linear_policy"]=policy
        p=out/f"job-{policy}.json"; p.write_text(json.dumps(variant,allow_nan=False)); files.append(p)
    common=[sys.executable,str(PROFILE)]
    for k in ("nex","clip","unet","decoder"):
        common.extend(["--"+k,str(getattr(a,k).resolve(strict=True))])
    common.extend(["--frame",str(a.frame),"--timeout",str(a.timeout)])
    pairs=[]; baseline=None; identity=None
    for i in range(a.pairs):
        reports={}; images={}
        for policy in ((0,1) if i%2==0 else (1,0)):
            d=out/f"pair-{i:02d}-policy-{policy}"
            print(f"Profiling pair {i+1}/{a.pairs}, policy {policy}",flush=True)
            with (out/(d.name+".log")).open("xb") as log:
                r=subprocess.run(common+["--job",str(files[policy]),"--out",str(d)],stdout=log,stderr=subprocess.STDOUT)
            assert r.returncode==0,f"profile failed: {d}"
            reports[policy]=json.loads((d/"report.json").read_bytes())
            p=d/"transition.png"
            assert sha(p)==reports[policy]["image_sha256"]
            images[policy]=png_pixels(p.read_bytes())
        ratio=compare(reports[0],reports[1],a.weight_cache_bytes)
        assert images[0]==images[1],"linear backend changed RGB"
        if baseline is None:
            baseline=images[0]; identity=reports[0]
        else:
            assert images[0]==baseline,"reference pixels changed across repetitions"
            for k in ("source_commit","binary_sha256","weights","platform","frame","job"):
                assert reports[0][k]==identity[k],k
        pairs.append(dict(pair=i,**ratio,reference=reports[0],candidate=reports[1]))
        (out/"partial.json").write_text(json.dumps(dict(status="incomplete",pairs=pairs),indent=2))
    report=dict(status="pass",experiment="packed-weight-cache" if a.weight_cache_bytes else "linear-policy",weight_cache_bytes=a.weight_cache_bytes,scope="profiled whole-frame A/B, exact decoded RGB, no external FP64 or semantic quality claim",
                pairs=pairs,paired_median_wall_ratio=statistics.median(p["wall_ratio"] for p in pairs),
                paired_median_unet_ratio=statistics.median(p["unet_ratio"] for p in pairs),
                paired_median_rss_ratio=statistics.median(p["rss_ratio"] for p in pairs),
                paired_median_rss_delta_bytes=statistics.median(p["rss_delta_bytes"] for p in pairs),
                note="RSS ratio is candidate/reference; less than 1 favors candidate. No separate warmup; alternating process order; one pair is exploratory, not a dependable performance result.")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="pairs"},indent=2))

if __name__=="__main__": main()
