#!/usr/bin/env python3
"""Four-step explicit-noise learned trajectory; not a visual-quality benchmark."""
import argparse
import hashlib
import json
import math
import pathlib
import platform
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from decimal import Decimal as D, localcontext
from cifar_full_check import config,model
from cifar_stem_check import SHA,REV,digest
from taesd_check import ROOT,measured
from nexvm_native import png_pixels

N=32*32*3
TIMES=(750,500,250,0)
def noise_bytes():
    rng=random.Random(20261210)
    return struct.pack("<"+"f"*(N*5),*(rng.gauss(0,1) for _ in range(N*5)))

def reference(path,cfg,noise):
    import torch
    m=model(path,cfg)
    z=torch.tensor(struct.unpack("<"+"f"*(N*5),noise),dtype=torch.float64).reshape(5,32,32,3).permute(0,3,1,2)
    x=z[0:1]; out=[]
    with localcontext() as ctx:
        ctx.prec=70; a=[]; p=D(1)
        for i in range(1000):
            p*=1-(D("0.0001")+D("0.0199")*i/999); a.append(float(p))
    with torch.inference_mode():
        for i,t in enumerate(TIMES):
            e=m(x,t).sample
            at=a[t]; clean=((x-math.sqrt(1-at)*e)/math.sqrt(at)).clamp(-1,1)
            if i==len(TIMES)-1:
                x=clean
            else:
                ap=a[TIMES[i+1]]; alpha=at/ap
                # Gaussian posterior in precision form, independent of NEX's
                # precomputed clean and current coefficients.
                variance=1/(1/(1-ap)+alpha/(1-alpha))
                mean=variance*(math.sqrt(ap)*clean/(1-ap)+math.sqrt(alpha)*x/(1-alpha))
                x=mean+math.sqrt(1-alpha)*z[i+1:i+2]
            out.extend(x.permute(0,2,3,1).reshape(-1).tolist())
    print(json.dumps(out))

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser()
    p.add_argument("--weights",type=pathlib.Path,required=True)
    p.add_argument("--config",type=pathlib.Path)
    p.add_argument("--noise",type=pathlib.Path)
    p.add_argument("--reference",action="store_true")
    p.add_argument("--nex",type=pathlib.Path)
    p.add_argument("--report",type=pathlib.Path)
    a=p.parse_args(); path=a.weights.resolve()
    assert digest(path)==SHA
    if a.reference:
        assert a.config and a.noise
        reference(path,json.loads(a.config.read_text()),a.noise.read_bytes()); return
    assert a.nex and a.nex.is_file() and a.report and not a.report.exists()
    exe=a.nex.resolve(); raw=noise_bytes()
    with tempfile.TemporaryDirectory(prefix="nex-cifar-sample-") as tmp:
        work=pathlib.Path(tmp); shutil.copyfile(path,work/"ddpm-cifar10.safetensors")
        cfg=work/"config.json"; cfg.write_text(json.dumps(config()))
        noise=work/"cifar-noise.bin"; noise.write_bytes(raw)
        ref,refstats=measured([sys.executable,str(pathlib.Path(__file__).resolve()),"--weights",str(path),"--config",str(cfg),"--noise",str(noise),"--reference"],work,1800)
        want=json.loads(ref); assert len(want)==4*N and all(map(math.isfinite,want))
        out,stats=measured([str(exe),"run",str(ROOT/"tests"/"image_external"/"cifar_sample.nex")],work,1800)
        lines=out.splitlines(); assert lines[-1]=="PASS CIFAR10 four-step sample"
        got=list(map(float,lines[:-1])); assert len(got)==len(want) and all(map(math.isfinite,got))
        diff=[x-y for x,y in zip(got,want)]
        assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,want)),max(map(abs,diff))
        expected=bytes(math.floor(127.5*(1+max(-1,min(1,x)))+.5) for x in want[-N:])
        image=(work/"cifar-sample.png").read_bytes()
        assert png_pixels(image)==(32,32,expected),"sample RGB differs"
        image_path=a.report.with_name("cifar-sample.png")
        with image_path.open("xb") as f: f.write(image)
    report={"schema":"nex-cifar-sample/1","source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
            "checkpoint_revision":REV,"checkpoint_sha256":SHA,"nex_binary_sha256":digest(exe),
            "noise_sha256":hashlib.sha256(raw).hexdigest(),"png_sha256":hashlib.sha256(image).hexdigest(),
            "platform":platform.platform(),"timesteps":TIMES,"reference":refstats,"nex":stats,
            "max_abs_error_by_step":[max(map(abs,diff[i*N:(i+1)*N])) for i in range(4)],
            "sample_values":len(got),"rgb_channels":N,"png_exact":True,
            "scope":"unconditional four-step learned sample with explicit shared noise and FP64 schedule; no text conditioning, quality or native VM throughput claim"}
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
