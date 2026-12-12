#!/usr/bin/env python3
"""Profile a real SD15 sequence frame; all inference and timing execute in NEX.
A diagnostic tool, not a speedup claim. Keep partial logs on failure.
"""
import argparse
import collections
import json
import math
import os
import pathlib
import platform
import subprocess
import tempfile

from sd15_transition_render import ROOT, TOOL, sha
from clip_sd15_check import SHA as CLIP_SHA
from sd15_spatial_check import SHA as UNET_SHA
from taesd_check import SHA as DECODER_SHA
from nexvm_native import png_pixels
from render_process import measure_render

def parse(lines,job,manifest):
    from sd15_guidance_curve import verify_manifest
    frame=manifest.get("frame",0)
    strength=verify_manifest(job,manifest,frame)
    from sd15_conditioning_path import active,verify_manifest as verify_context
    from sd15_camera_path import reuse_sources
    sources=reuse_sources(job) if active(job) else []
    verify_context(job,manifest,sources,frame)
    from sd15_sequence_audio import verify_manifest as verify_audio
    verify_audio(job,manifest)
    assert lines[0]=="NEX-RENDER-PROFILE/1"
    at=1
    def timing(tag):
        nonlocal at
        name,v=lines[at].split(); at+=1
        value=float(v)
        assert name==tag and math.isfinite(value) and value>=0
        return value
    result={"clip_seconds":timing("CLIP"),"open_seconds":timing("OPEN")}
    if strength: result["guidance_rescale"]=strength
    stages=[]; ddim=[]
    passes=1 if job["guidance"] in (0,1) else 2
    for step in range(job["steps"]):
        assert lines[at]==f"STEP {step}"; at+=1
        for branch in range(passes):
            for i in range(1,33):
                tag,idx,count,elapsed=lines[at].split(); at+=1
                elapsed=float(elapsed)
                assert tag=="STAGE" and int(idx)==i and int(count)>0
                assert math.isfinite(elapsed) and elapsed>=0
                stages.append(dict(step=step,branch=("negative" if job["guidance"]==0 or passes==2 and branch==0 else "positive"),
                                   stage=i,values=int(count),seconds=elapsed))
        ddim.append(timing("DDIM"))
    result.update(decode_seconds=timing("DECODE"),png_seconds=timing("PNG"))
    budget=job.get("weight_cache_bytes",0)
    assert type(budget) is int and 0<=budget<=268435456
    assert manifest.get("weight_cache_bytes",0)==budget
    if budget:
        tag,entries,used,hits,misses,avoided=lines[at].split(); at+=1
        entries,used,hits,misses,avoided=map(int,(entries,used,hits,misses,avoided))
        assert tag=="WEIGHT_CACHE" and 0<=entries<=512 and 0<=used<=budget
        assert used%8==0 and 8*entries<=used and (entries==0)==(used==0)
        assert hits>=0 and misses>=entries and misses>0 and avoided>=0
        assert (hits==0)==(avoided==0)
        assert hits==0 or entries>0
        assert 2*hits<=avoided<=4*1048576*hits
        result["weight_cache"]=dict(entries=entries,logical_bytes=used,hits=hits,misses=misses,
                                    avoided_source_bytes=avoided)
    assert at==len(lines)-1
    emitted=json.loads(lines[at]); assert emitted==manifest
    verify_manifest(job,emitted,frame)
    verify_context(job,emitted,sources,frame)
    verify_audio(job,emitted)
    assert manifest["unet_calls"]==len(stages)//32==job["steps"]*passes
    sums=collections.defaultdict(float)
    for s in stages: sums[s["stage"]]+=s["seconds"]
    total=sum(sums.values())
    result.update(unet_seconds=total,ddim_seconds=sum(ddim),stages=stages,
                  stage_ranking=[dict(stage=k,seconds=v,unet_fraction=v/total if total else None)
                                 for k,v in sorted(sums.items(),key=lambda kv:-kv[1])])
    return result

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("nex","clip","unet","decoder","job","out"):
        ap.add_argument("--"+k,type=pathlib.Path,required=True)
    ap.add_argument("--frame",type=int,default=0)
    ap.add_argument("--timeout",type=int,default=14400)
    ap.add_argument("--baseline-png",type=pathlib.Path,
                    help="optional trusted unprofiled image from identical source/binary/job/weights")
    a=ap.parse_args()
    assert a.timeout>0 and a.job.stat().st_size<=65536
    job=json.loads(a.job.read_bytes()); exe=a.nex.resolve(strict=True)
    paths=[(a.clip.resolve(strict=True),CLIP_SHA,"clip-sd15.safetensors"),
           (a.unet.resolve(strict=True),UNET_SHA,"sd15-unet.safetensors"),
           (a.decoder.resolve(strict=True),DECODER_SHA,"taesd_decoder.safetensors")]
    for p,h,_ in paths: assert sha(p)==h,p
    git=lambda *args: subprocess.check_output(["git","-C",str(ROOT),*args],text=True).strip()
    assert not git("status","--porcelain","--untracked-files=no"),"tracked checkout must be clean"
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    report=dict(schema="nex-render-profile/2",source_commit=git("rev-parse","HEAD"),
                binary_sha256=sha(exe),weights={name:h for _,h,name in paths},
                platform=platform.platform(),job=job,frame=a.frame,status="incomplete")
    (out/"identity.json").write_text(json.dumps(report,indent=2))
    with tempfile.TemporaryDirectory(prefix="profile-",dir=out) as tmp:
        d=pathlib.Path(tmp)
        (d/"sd15-transition.json").write_bytes(a.job.read_bytes())
        for p,_,name in paths: (d/name).symlink_to(p)
        cmd=[str(exe),"run",str(TOOL)]
        env=dict(os.environ,NEX_NO_UPDATE="1")
        r=subprocess.run(cmd+["-1",str(a.frame)],cwd=d,env=env,capture_output=True,text=True,timeout=300)
        assert r.returncode==0,r.stderr
        plan=json.loads(r.stdout)
        assert plan["frame"]==a.frame
        report.update(measure_render(cmd+["5",str(a.frame)],d,env,out/"profile.log",a.timeout))
        report["log_sha256"]=sha(out/"profile.log")
        if report["status"]=="completed":
            try:
                report.update(parse((out/"profile.log").read_text().splitlines(),job,plan))
                image=d/"transition.png"
                actual=png_pixels(image.read_bytes())
                assert actual[:2]==(plan["width"],plan["height"])
                (out/"transition.png").write_bytes(image.read_bytes())
                report["image_sha256"]=sha(out/"transition.png")
                report["status"]="profiled"
                if a.baseline_png:
                    assert actual==png_pixels(a.baseline_png.read_bytes())
                    report["baseline_rgb_equal"]=True
                    report["baseline_sha256"]=sha(a.baseline_png)
            except (AssertionError,ValueError,IndexError,KeyError) as e:
                report["status"]="validation_failure"; report["error"]=str(e)
        (out/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    if report["status"]!="profiled": raise SystemExit(1)

if __name__=="__main__": main()
