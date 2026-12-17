"""A/B exact source overlays with the same NEX executable and independent oracle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time

from flux2_vae_patch_cache_check import checkpoint
from flux2_vae_check import near,parse_rgb
from flux2_vae_oracle import conv,up

ROOT=Path(__file__).resolve().parents[1]
ENV=dict(os.environ,NEX_NO_UPDATE="1",GOMAXPROCS="1")
CASES=(("patch_cache",(32,32,32,5,3,4,32,2,0)),
       ("virtual_up",(16,16,32,5,3,32,2,0,1)))

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("nex",type=Path);p.add_argument("--baseline-root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();exe=a.nex.resolve(strict=True)
    if a.out.exists():raise FileExistsError(a.out)
    roots={"checked":a.baseline_root.resolve(strict=True),"prechecked":ROOT}
    report=dict(schema="nex-flux2-prechecked-conv-ab/1",platform=platform.platform(),
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
        thread_policy="GOMAXPROCS=1",nex_sha256=digest(exe),
        scope="exec process wall time with fixture reading and assertions, not source compilation or kernel-only timing",
        source_sha256={name:{path:digest(root/path) for path in
            ("lib/flux2_narrow_gemm.nex","lib/flux2_vae_conv.nex","lib/tensor.nex",
             "tools/creator_flux2_patch_cache_check.nex","tools/creator_flux2_virtual_up_check.nex")}
            for name,root in roots.items()},cases=[])
    with tempfile.TemporaryDirectory(prefix="nex-conv-ab-") as tmp:
        work=Path(tmp);fixture=work/"conv-probe.safetensors"
        for probe,args in CASES:
            h,w,ci,co,k=args[:5]
            weight,bias=checkpoint(fixture,ci,co,k,4);frozen=fixture.read_bytes()
            x=[((i*13)%37-18)/16 for i in range(h*w*ci)]
            if probe=="virtual_up":want=conv(up(x,h,w,ci),2*h,2*w,ci,co,k,weight,bias)
            else:want=conv(x,h,w,ci,co,k,weight,bias)
            marker="NEX-FLUX2-"+probe.replace("_","-").upper()+"/1"
            paths={}
            for label,root in roots.items():
                bc=work/(probe+"-"+label+".nxb")
                subprocess.run([str(exe),"build",str(root/"tools"/("creator_flux2_"+probe+"_check.nex")),"-o",str(bc)],
                    cwd=work,env=ENV,check=True,timeout=180,stdout=subprocess.DEVNULL)
                paths[label]=bc
            hashes={label:digest(path) for label,path in paths.items()}
            samples={label:[] for label in paths};errors=[];ref=None
            for order in (("checked","prechecked"),("prechecked","checked"),("checked","prechecked")):
                for label in order:
                    start=time.perf_counter()
                    proc=subprocess.run([str(exe),"exec",str(paths[label]),*map(str,args)],cwd=work,
                        env=ENV,capture_output=True,timeout=180)
                    elapsed=time.perf_counter()-start
                    actual=parse_rgb(proc,marker);errors.append(near(actual,want))
                    if ref is None:ref=actual
                    assert actual==ref and fixture.read_bytes()==frozen
                    samples[label].append(elapsed)
                    print(probe,label,elapsed,errors[-1],flush=True)
            assert all(digest(path)==hashes[label] for label,path in paths.items())
            row=dict(probe=probe,args=args,bytecode_sha256=hashes,samples=samples,max_abs_error=max(errors),
                fields=len(want),speedup=statistics.median(samples["checked"])/statistics.median(samples["prechecked"]))
            report["cases"].append(row)
    assert digest(exe)==report["nex_sha256"]
    with a.out.open("x") as out:json.dump(report,out,indent=2,allow_nan=False);out.write("\n")

if __name__=="__main__":main()
