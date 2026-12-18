"""Verify a whole synthetic decoder wide enough to use the gather window."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time

from flux2_vae_check import ROOT,checkpoint,fixture,near,parse_rgb,png_pixels
from flux2_vae_oracle import decode,rgb8,rows

ENV=dict(os.environ,NEX_NO_UPDATE="1",GOMAXPROCS="1")
ENTRY="tools/creator_flux2_decode.nex"
SOURCES=(ENTRY,"lib/flux2_vae_conv.nex","lib/flux2_narrow_gemm.nex")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def build(exe,root,work,label):
    bc=work/(label+".nxb")
    subprocess.run([str(exe),"build",str(root/ENTRY),"-o",str(bc)],check=True,
                   cwd=work,env=ENV,timeout=180,stdout=subprocess.DEVNULL)
    return bc,dict(bytecode_sha256=digest(bc),source_sha256={p:digest(root/p) for p in SOURCES})

def main():
    if not __debug__:raise SystemExit("assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nex",type=Path)
    parser.add_argument("--baseline-root",type=Path,help="optional separate tree for the scalar baseline")
    parser.add_argument("--out",type=Path,help="warm up, time balanced orders and save a new report")
    a=parser.parse_args();exe=a.nex.resolve(strict=True)
    if a.out and a.out.exists():raise FileExistsError(a.out)
    j,p,x=fixture(stages=(16,16,16,4))
    g=j["geometry"];ph=j["patch_height"];pw=j["patch_width"]
    want=decode(x,ph,pw,g,p);pixels=rgb8(want)
    assert len(pixels)==16*pw*16*ph*3 and len(set(pixels))>16
    report=dict(schema="nex-flux2-window-decode/1",platform=platform.platform(),
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
        thread_policy="GOMAXPROCS=1",nex_sha256=digest(exe),driver_sha256=digest(Path(__file__)),
        geometry=g,patch_height=ph,patch_width=pw,expected_rgb8_sha256=hashlib.sha256(pixels).hexdigest(),
        scope="synthetic exec wall time through PNG and RGB stdout, including process startup and file reads",
        programs={},cases=[])
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp);asset=work/"flux2-decoder.safetensors";image=work/"flux2.png"
        spec=work/"flux2-decode.json"
        checkpoint(asset,g,p);report["weights_sha256"]=digest(asset)
        bc,report["programs"]["candidate"]=build(exe,ROOT,work,"candidate")
        routes={"scalar":(bc,0),"cpu":(bc,2)}
        if a.baseline_root:
            base,report["programs"]["baseline"]=build(exe,a.baseline_root.resolve(strict=True),work,"baseline")
            routes["baseline"]=(base,0)
        orders=list(itertools.permutations(routes)) if a.out else [tuple(routes)]
        report["orders"]=orders
        for itile,tile,panel in ((1,7,3),(2,31,2)):
            opts=[itile,tile,panel]
            obj=dict(j,opts=opts,latents=rows(x,itile*4*g[0]))
            spec.write_text(json.dumps(obj,allow_nan=False))
            frozen=digest(spec);errors=dict.fromkeys(routes,0.)
            def invoke(name):
                program,backend=routes[name]
                image.unlink(missing_ok=True)
                start=time.perf_counter()
                q=subprocess.run([str(exe),"exec",str(program),"0",str(backend)],
                    cwd=work,capture_output=True,env=ENV,timeout=180)
                wall=time.perf_counter()-start
                y=parse_rgb(q,"NEX-FLUX2-DECODE/1")
                errors[name]=max(errors[name],near(y,want))
                assert png_pixels(image,16*pw,16*ph)==rgb8(y)==pixels,(opts,name)
                assert digest(asset)==report["weights_sha256"] and digest(spec)==frozen
                return wall,digest(image)
            if a.out:
                for name in routes:invoke(name)
            times={name:[] for name in routes};pngs=set()
            for order in orders:
                for name in order:
                    wall,png=invoke(name);times[name].append(wall);pngs.add(png)
            med={k:statistics.median(v) for k,v in times.items()}
            case=dict(opts=opts,job_sha256=frozen,wall_s=times,median_s=med,
                      max_abs_error=errors,png_sha256=sorted(pngs),cpu_vs_scalar=med["scalar"]/med["cpu"])
            if "baseline" in routes:case["scalar_vs_baseline"]=med["baseline"]/med["scalar"]
            report["cases"].append(case)
            print(json.dumps(case,allow_nan=False),flush=True)
        for name,program in report["programs"].items():
            assert digest(work/(name+".nxb"))==program["bytecode_sha256"]
    assert digest(exe)==report["nex_sha256"]
    if a.out:
        with a.out.open("x") as f:json.dump(report,f,indent=2,allow_nan=False);f.write("\n")
    print("PASS whole wide synthetic decoder, unchanged checkpoint and exact RGB8 across schedules")

if __name__=="__main__":main()
