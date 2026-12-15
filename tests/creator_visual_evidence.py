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

def attempt(label, action):
    start=time.monotonic()
    try:
        return dict(name=label,status="pass",artifact=action(),
                    wall_seconds=time.monotonic()-start)
    except subprocess.TimeoutExpired as exc:
        return dict(name=label,status="timeout",budget_seconds=exc.timeout,
                    wall_seconds=time.monotonic()-start)
    except Exception as exc:
        return dict(name=label,status="fail",error_type=type(exc).__name__,
                    error=str(exc)[-2000:],wall_seconds=time.monotonic()-start)

def procedural(exe,out,source,name,w,h,run_timeout=240,interpret_timeout=240):
    routes=[]
    for route,budget in (("run",run_timeout),("interpret",interpret_timeout)):
        def render():
            with tempfile.TemporaryDirectory() as tmp:
                work=Path(tmp)
                _,elapsed=invoke(exe,work,route,source,[w,h],timeout=budget)
                data=(work/name).read_bytes()
                filename=Path(name).stem+"-"+route+".png"
                record=evidence(filename,data,w,h,"procedural",source,route,elapsed)
                record["verification"]="single-route"
                publish(out,filename,data)
                return record
        routes.append(attempt(route,render))
    case=dict(name=name,status="fail",routes=routes)
    if all(r["status"]=="pass" for r in routes):
        def parity():
            first,second=(r["artifact"] for r in routes)
            raw=(out/first["file"]).read_bytes()
            need(raw==(out/second["file"]).read_bytes(),
                 f"{name}: run/interpret bytes differ")
            record=evidence(name,raw,w,h,"procedural",source,"run/interpret",
                            [r["artifact"]["wall_seconds"] for r in routes])
            record["verification"]="byte-identical"
            publish(out,name,raw)
            return record
        case["parity"]=attempt("byte-parity",parity)
        if case["parity"]["status"]=="pass":
            case.update(status="pass",artifact=case["parity"]["artifact"])
    return case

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

def save_manifest(out,manifest):
    temp=out/".manifest.tmp"
    with temp.open("wb") as f:
        f.write(canonical(manifest)+b"\n")
    os.replace(temp,out/"manifest.json")

def run_suite(exe,out,revision,procedural_only=False,run_timeout=240,
              interpret_timeout=240):
    tasks=[
        ("aurora.png",lambda:procedural(exe,out,"examples/aurora.nex",
             "aurora.png",800,500,run_timeout,interpret_timeout)),
        ("rain-study.png",lambda:procedural(exe,out,"examples/creator/rain-study.nex",
             "rain-study.png",512,320,run_timeout,interpret_timeout)),
    ]
    if not procedural_only:
        tasks.append(("klein-synthetic.png",lambda:attempt("klein-synthetic.png",
                     lambda:synthetic(exe,out))))
    manifest=dict(schema="nex-visual-evidence/2",revision=revision,
        runtime_sha256=digest(exe),status="incomplete",artifacts=[],cases=[],
        expected_cases=[name for name,_ in tasks],
        budgets_seconds=dict(run=run_timeout,interpret=interpret_timeout,synthetic_route=180),
        scope="procedural graphics and synthetic model fixture, not pretrained inference or visual quality")
    save_manifest(out,manifest)
    for name,action in tasks:
        try:
            case=action()
        except Exception as exc:
            case=dict(name=name,status="fail",error_type=type(exc).__name__,
                      error=str(exc)[-2000:])
        manifest["cases"].append(case)
        if case["status"]=="pass":
            manifest["artifacts"].append(case["artifact"])
        save_manifest(out,manifest)
    manifest["status"]="pass" if all(c["status"]=="pass" for c in manifest["cases"]) else "fail"
    save_manifest(out,manifest)
    return manifest

def budget(value):
    n=int(value)
    if not 1<=n<=900:raise argparse.ArgumentTypeError("budget must be 1..900 seconds")
    return n

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("nex",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--procedural-only",action="store_true")
    p.add_argument("--run-timeout",type=budget,default=240)
    p.add_argument("--interpret-timeout",type=budget,default=240)
    a=p.parse_args()
    exe=a.nex.resolve(strict=True)
    revision=subprocess.check_output(["git","-C",ROOT,"rev-parse","HEAD"],text=True).strip()
    need(not subprocess.check_output(["git","-C",ROOT,"status","--porcelain","--untracked-files=no"]).strip(),
         "tracked source tree differs from revision")
    out=a.out.absolute();out.mkdir(parents=True,exist_ok=False)
    manifest=run_suite(exe,out,revision,a.procedural_only,a.run_timeout,a.interpret_timeout)
    print(json.dumps(manifest,sort_keys=True),flush=True)
    return 0 if manifest["status"]=="pass" else 1

if __name__=="__main__":sys.exit(main())
