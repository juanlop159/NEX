#!/usr/bin/env python3
"""Paired fresh-process original-weight spatial attention A/B, not full U-Net."""
import argparse,hashlib,json,math,pathlib,statistics,subprocess,tempfile
from taesd_check import ROOT,measured
from sd15_spatial_check import digest,SHA,REV

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=pathlib.Path,required=True)
    p.add_argument("--nex",type=pathlib.Path,required=True)
    p.add_argument("--report",type=pathlib.Path,required=True)
    p.add_argument("--steps",type=int,choices=range(2,9),default=3)
    p.add_argument("--pairs",type=int,choices=range(1,6),default=3)
    p.add_argument("--timeout",type=int,default=1800)
    a=p.parse_args(); path=a.weights.resolve(); exe=a.nex.resolve()
    assert digest(path)==SHA and not a.report.exists()
    src=ROOT/"tests/image_external/sd15_kv_ab.nex"; samples=[]; golden=None
    with tempfile.TemporaryDirectory(prefix="nex-sd-kv-ab-") as tmp:
        d=pathlib.Path(tmp); (d/"sd15-unet.safetensors").symlink_to(path)
        def run(mode):
            out,stats=measured([str(exe),"run",str(src),str(mode),str(a.steps)],d,a.timeout)
            lines=out.splitlines(); assert lines[-1]=="PASS original SD spatial KV reuse"
            v=list(map(float,lines[:-1])); assert len(v)==1280*a.steps and all(map(math.isfinite,v))
            assert sum(abs(x-y) for x,y in zip(v[:1280],v[1280:2560]))>1e-6
            return out,stats
        # Same fresh-process setup, warm file cache once for both routes.
        for mode in (0,1):
            out,_=run(mode)
            if golden is None: golden=out
            else: assert out==golden,"cached route changed output"
        for i in range(a.pairs):
            pair={}
            for mode in ((0,1) if i%2==0 else (1,0)):
                out,stats=run(mode); assert out==golden,"output mismatch"
                pair["cached" if mode else "uncached"]=stats
            pair["wall_ratio"]=pair["uncached"]["wall_seconds"]/pair["cached"]["wall_seconds"]
            samples.append(pair)
    report=dict(schema="nex-sd15-spatial-kv-ab/1",revision=REV,checkpoint_sha256=SHA,
                source_commit=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                binary_sha256=digest(exe),steps=a.steps,pairs=samples,
                logical_cache_bytes=2*8*77*320,avoided_pair_projections=a.steps-1,
                exact_output_sha256=hashlib.sha256(golden.encode()).hexdigest(),
                median_paired_wall_ratio=statistics.median(p["wall_ratio"] for p in samples),
                scope="one original-weight 2x2 spatial block, fixed synthetic 77-token context, distinct visual inputs, paired cold processes after file-cache warmup; not full U-Net")
    with a.report.open("x") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
