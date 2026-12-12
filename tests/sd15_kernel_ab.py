#!/usr/bin/env python3
"""Paired real-weight kernel timing, exact output and independent FP64 oracle."""
import argparse,hashlib,json,math,pathlib,statistics,subprocess,tempfile,platform,os
from taesd_check import ROOT,measured
from sd15_spatial_check import digest,SHA as UNET_SHA
from clip_sd15_check import SHA as CLIP_SHA

def reference(path,route):
    import torch
    from torch.nn import functional as F
    from safetensors import safe_open
    torch.set_num_threads(1)
    with safe_open(str(path),framework="pt",device="cpu") as s,torch.inference_mode():
        def w(n): return s.get_tensor(n).to(torch.float64)
        if route==0:
            n="text_model.encoder.layers.0.mlp.fc1"
            x=torch.tensor([(i*13%61-30)/32 for i in range(77*768)],dtype=torch.float64).reshape(77,768)
            return F.linear(x,w(n+".weight"),w(n+".bias")).reshape(-1).tolist()
        if route in (1,6):
            n="down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k"
            x=torch.tensor([(i*11%61-30)/32 for i in range(77*768)],dtype=torch.float64).reshape(77,768)
            return F.linear(x,w(n+".weight")).reshape(-1).tolist()
        if route in (3,4):
            side=8 if route==3 else 16
            n="down_blocks.0.resnets.0.conv1"
            x=torch.tensor([(i*7%53-26)/32 for i in range(side*side*320)],dtype=torch.float64).reshape(1,side,side,320).permute(0,3,1,2)
            return F.conv2d(x,w(n+".weight"),w(n+".bias"),padding=1).permute(0,2,3,1).reshape(-1).tolist()
        if route==5:
            n="down_blocks.0.attentions.0.proj_in"
            x=torch.tensor([(i*11%61-30)/32 for i in range(256*320)],dtype=torch.float64).reshape(256,320)
            return F.linear(x,w(n+".weight").reshape(320,320),w(n+".bias")).reshape(-1).tolist()
        n="down_blocks.0.downsamplers.0.conv"
        x=torch.tensor([(i*7%53-26)/32 for i in range(8*8*320)],dtype=torch.float64).reshape(1,8,8,320).permute(0,3,1,2)
        return F.conv2d(x,w(n+".weight"),w(n+".bias"),stride=2,padding=1).permute(0,2,3,1).reshape(-1).tolist()

def parse_output(out,timed):
    lines=out.splitlines(keepends=True); elapsed=None
    if timed:
        assert len(lines)>=4 and lines[0].strip()=="NEX-KERNEL-SECONDS/1"
        elapsed=float(lines[1]); assert math.isfinite(elapsed) and elapsed>0
        lines=lines[2:]
    assert lines[-1].strip()=="PASS SD original weight kernel"
    got=list(map(float,lines[:-1]))
    return "".join(lines),got,elapsed

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clip",type=pathlib.Path,required=True); ap.add_argument("--unet",type=pathlib.Path,required=True)
    ap.add_argument("--nex",type=pathlib.Path,required=True); ap.add_argument("--report",type=pathlib.Path,required=True)
    ap.add_argument("--route",type=int,choices=range(7)); ap.add_argument("--pairs",type=int,choices=range(1,6),default=3)
    ap.add_argument("--timeout",type=int,default=600)
    ap.add_argument("--kernel-timing",action="store_true",help="also measure range load and kernel math before output serialization")
    a=ap.parse_args()
    clip=a.clip.resolve(); unet=a.unet.resolve(); exe=a.nex.resolve()
    assert digest(clip)==CLIP_SHA and digest(unet)==UNET_SHA and not a.report.exists()
    src=ROOT/"tests/image_external/sd15_kernel_ab.nex"; cases=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp); (d/"clip-sd15.safetensors").symlink_to(clip); (d/"sd15-unet.safetensors").symlink_to(unet)
        for route in ((a.route,) if a.route is not None else (0,1,2)):
            want=reference(clip if route==0 else unet,route)
            gold=None; pairs=[]; err=None
            def run(mode):
                out,stats=measured([str(exe),"run",str(src),str(route),str(mode+2 if a.kernel_timing else mode)],d,a.timeout)
                out,got,elapsed=parse_output(out,a.kernel_timing)
                if elapsed is not None: stats["kernel_seconds"]=elapsed
                assert len(got)==len(want)
                assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,want))
                return out,stats,max(abs(x-y) for x,y in zip(got,want))
            for mode in (0,1):
                out,_,err=run(mode)
                if gold is None: gold=out
                else: assert out==gold,"new route changed serialized values"
            for i in range(a.pairs):
                pair={}
                for mode in ((0,1) if i%2==0 else (1,0)):
                    out,stats,_=run(mode); assert out==gold
                    pair["candidate" if mode else "reference"]=stats
                pair["wall_ratio"]=pair["reference"]["wall_seconds"]/pair["candidate"]["wall_seconds"]
                if a.kernel_timing: pair["kernel_ratio"]=pair["reference"]["kernel_seconds"]/pair["candidate"]["kernel_seconds"]
                pairs.append(pair)
            cases.append(dict(route=route,values=len(want),max_abs_error=err,exact_output_sha256=hashlib.sha256(gold.encode()).hexdigest(),
                              paired_median_ratio=statistics.median(p["wall_ratio"] for p in pairs),pairs=pairs))
            if a.kernel_timing: cases[-1]["paired_median_kernel_ratio"]=statistics.median(p["kernel_ratio"] for p in pairs)
    report=dict(schema="nex-sd15-kernels-ab/1",platform=platform.platform(),machine=platform.machine(),logical_cpus=os.cpu_count(),source_commit=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                binary_sha256=digest(exe),clip_sha256=CLIP_SHA,unet_sha256=UNET_SHA,cases=cases,
                kernel_timing=a.kernel_timing,scope="individual original-weight kernels, warmup then alternating fresh processes; wall includes output serialization; optional kernel time includes weight range reads and math but excludes source open/input construction/output printing; not whole-network performance")
    with a.report.open("x") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
