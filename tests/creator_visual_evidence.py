"""Actual NEX visual artifacts, reproducibility and machine-readable provenance.

Procedural illustrations and synthetic learned fixtures are separate evidence.
Never label either as real-weight text-to-image quality.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from vision_io import check_image,canonical,sha
from flux2_vae_check import png_pixels,near,parse_rgb,checkpoint as vae_checkpoint
from flux2_vae_oracle import rgb8
from qwen_klein_vae_check import fixture,oracle
from qwen_context_check import pack
from modern_klein_velocity_check import checkpoint as klein_checkpoint
from klein_seeded_check import initial,coordinates

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def need(ok,msg):
    if not ok:raise ValueError(msg)

def invoke(exe,work,route,source,args,timeout=180):
    start=time.monotonic()
    result=subprocess.run([str(exe),route,str(ROOT/source),*map(str,args)],cwd=work,
        capture_output=True,timeout=timeout,env=dict(os.environ,NEX_NO_UPDATE="1"))
    need(result.returncode==0,f"{source} {route} failed: "+result.stderr.decode(errors="replace")[-1000:])
    return result,time.monotonic()-start

def publish(out,name,data):
    with (out/name).open("xb") as f:f.write(data)

def evidence(name,data,w,h,kind,source,route,seconds):
    check_image(data,dict(width=w,height=h))
    return dict(file=name,width=w,height=h,kind=kind,source=source,source_sha256=digest(ROOT/source),
        route=route,sha256=sha(data),bytes=len(data),wall_seconds=seconds,
        real_pretrained_weights=False,quality="unverified")

def procedural(exe,out,source,name,w,h):
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp);raw=[];times=[]
        for route in ("run","interpret"):
            _,elapsed=invoke(exe,work,route,source,[w,h],timeout=240)
            path=work/name;data=path.read_bytes();check_image(data,dict(width=w,height=h))
            raw.append(data);times.append(elapsed);path.unlink()
        need(raw[0]==raw[1],f"{name}: run/interpret bytes differ")
        publish(out,name,raw[0])
        return evidence(name,raw[0],w,h,"procedural",source,"run/interpret",times)

def synthetic(exe,out):
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp);j,qd,qw,kw,vw,_=fixture()
        k,q,v=j["klein"],j["qwen"],j["vae"];ph,pw=v["patch_height"],v["patch_width"]
        d=k["geometry"][0];nt=len(q["ids"]);names=list(qd)
        pack(work/"qwen-0.safetensors",names[::2],qd,qw);pack(work/"qwen-1.safetensors",names[1::2],qd,qw)
        (work/"klein-transformer.safetensors").write_bytes(klein_checkpoint(kw,k["geometry"]))
        vae_checkpoint(work/"flux2-decoder.safetensors",v["geometry"],vw)
        weights={p.name:digest(p) for p in work.glob("*.safetensors")}
        seeded=dict(schema="nex-klein-seeded/1",seed=17,
            qwen={x:y for x,y in q.items() if x!="positions"},
            klein={x:y for x,y in k.items() if x not in ("image","ids","step","context","time")},vae=v)
        expected=dict(j,klein=dict(k,ids=coordinates(nt,ph,pw)))
        want=oracle(expected,qw,kw,vw,initial(ph,pw,d,17))
        (work/"klein-seeded.json").write_bytes(canonical(seeded)+b"\n")
        source="tools/creator_klein_seeded.nex";raw=[];times=[];errors=[]
        for route in ("run","interpret"):
            r,elapsed=invoke(exe,work,route,source,[0,0,1])
            values=parse_rgb(r,"NEX-KLEIN-SEEDED/1");near(values,want)
            image=work/"flux2.png";pixels=png_pixels(image,16*pw,16*ph)
            need(pixels==rgb8(values),"raster differs from native trace")
            need(pixels==rgb8(want),"raster differs from independent oracle")
            raw.append(image.read_bytes());times.append(elapsed)
            errors.append(max(abs(a-b) for a,b in zip(values,want)));image.unlink()
        need(raw[0]==raw[1],"synthetic learned fixture PNG differs between routes")
        need(weights=={p.name:digest(p) for p in work.glob("*.safetensors")},"weights mutated")
        name="klein-synthetic.png";publish(out,name,raw[0])
        # Tiny artifact is also recoverable from job logs without a ZIP.
        need(len(raw[0])<=16384,"preview exceeds log budget")
        print("NEX_SYNTHETIC_PNG_BASE64="+base64.b64encode(raw[0]).decode("ascii"),flush=True)
        record=evidence(name,raw[0],16*pw,16*ph,"synthetic-neural-fixture",source,"run/interpret",times)
        record.update(seed=17,independent_oracle_max_absolute_error=max(errors),weight_sha256=weights)
        return record

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("nex",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--procedural-only",action="store_true");a=p.parse_args()
    exe=a.nex.resolve(strict=True);out=a.out.absolute();out.mkdir(parents=True,exist_ok=False)
    revision=subprocess.check_output(["git","-C",ROOT,"rev-parse","HEAD"],text=True).strip()
    need(not subprocess.check_output(["git","-C",ROOT,"status","--porcelain","--untracked-files=no"]).strip(),
         "tracked source tree differs from revision")
    records=[procedural(exe,out,"examples/aurora.nex","aurora.png",800,500),
             procedural(exe,out,"examples/creator/rain-study.nex","rain-study.png",512,320)]
    if not a.procedural_only:records.append(synthetic(exe,out))
    manifest=dict(schema="nex-visual-evidence/1",revision=revision,runtime_sha256=digest(exe),artifacts=records,
        scope="procedural graphics and synthetic model fixture, not pretrained inference or visual quality")
    publish(out,"manifest.json",canonical(manifest)+b"\n")
    print(json.dumps(manifest,sort_keys=True),flush=True)
if __name__=="__main__":main()
