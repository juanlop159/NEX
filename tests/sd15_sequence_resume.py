#!/usr/bin/env python3
"""Durable frame-level sequence driver. All image/audio/video production is NEX.
Trusted local files; same source, binary, weights, job and platform on resume.
A power loss can discard the current frame, never a committed earlier frame.
"""
import argparse
import fcntl
import json
import os
import pathlib
import platform
import shutil
import subprocess
import tempfile
import wave

from sd15_transition_render import ROOT, TOOL, sha, chunks
from sd15_journey_resume import canonical, load_state, save_state
from nexvm_native import png_pixels
from clip_sd15_check import SHA as CLIP_SHA
from sd15_spatial_check import SHA as UNET_SHA
from taesd_check import SHA as DECODER_SHA, measured

def commit_file(src, dst):
    """Persist complete file before the corresponding state commit."""
    fd,name=tempfile.mkstemp(dir=dst.parent,prefix=".media-")
    try:
        with os.fdopen(fd,"wb") as f, src.open("rb") as inp:
            shutil.copyfileobj(inp,f); f.flush(); os.fsync(f.fileno())
        os.replace(name,dst)
        fd=os.open(dst.parent,os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
    finally:
        if os.path.exists(name): os.unlink(name)

def frame_path(out,i):
    return out/f"frame_{i:03d}.png"

def inspect_png(p,w,h):
    assert p.is_file() and not p.is_symlink() and p.stat().st_size<=4*1024*1024
    x,y,rgb=png_pixels(p.read_bytes())
    assert (x,y,len(rgb))==(w,h,w*h*3)
    return sha(p)

def verify_prefix(out,state,w,h,n,job=None):
    assert isinstance(state,list) and len(state)<=n
    for i,r in enumerate(state):
        assert r["frame"]==i
        assert inspect_png(frame_path(out,i),w,h)==r["sha256"],f"frame {i} changed"
        if job is not None:
            source=reuse_source(job,i)
            if source==i:
                assert "reused_from" not in r["metrics"]
            else:
                if job.get("reuse_identical")==1: source=i-1
                assert r["metrics"]=={"reused_from":source}
                assert r["sha256"]==state[source]["sha256"],"reused frame differs from source"

def crop(job,i):
    from sd15_camera_path import job_coords
    return job_coords(job)[i]

def reuse_source(job,i):
    if not job.get("reuse_identical",0): return i
    from sd15_camera_path import reuse_sources
    return reuse_sources(job)[i]

def reusable(job,i):
    return reuse_source(job,i)!=i

def advance(out,identity,n,w,h,produce,limit=0):
    """Injectable producer for tests; never trust uncommitted media on resume."""
    ledger=out/"frames-state.json"
    state=load_state(ledger,identity)
    if state is None: state=[]
    job=identity["job"]
    verify_prefix(out,state,w,h,n,job)
    start=len(state)
    while len(state)<n and (not limit or len(state)-start<limit):
        i=len(state)
        dst=frame_path(out,i)
        assert not dst.is_symlink()
        source=reuse_source(job,i)
        if source!=i:
            # Mode 1 retains the historical immediate-parent ledger.
            if job.get("reuse_identical")==1: source=i-1
            assert 0<=source<i
            commit_file(frame_path(out,source),dst)
            metrics=dict(reused_from=source)
        else:
            with tempfile.TemporaryDirectory(prefix="render-",dir=out) as tmp:
                path,metrics=produce(i,pathlib.Path(tmp))
                inspect_png(path,w,h)
                commit_file(path,dst)
        state.append(dict(frame=i,sha256=inspect_png(dst,w,h),metrics=metrics))
        save_state(ledger,identity,state)
        print(f"Committed frame {i+1}/{n}",flush=True)
    return state

def check_video(out,n,fps):
    with wave.open(str(out/"resonance.wav"),"rb") as f:
        count=n*48000//fps
        assert (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes())==(2,2,48000,count)
        assert f.readframes(count)==bytes(count*4)
    avi=(out/"sequence.avi").read_bytes()
    assert avi[:4]==b"RIFF" and avi[8:12]==b"AVI " and int.from_bytes(avi[4:8],"little")==len(avi)-8
    movi=[(b,s) for t,b,s in chunks(avi,12,len(avi)) if t==b"LIST" and avi[b:b+4]==b"movi"]
    assert len(movi)==1
    b,s=movi[0]; packets=list(chunks(avi,b+4,b+s))
    assert [t for t,_,_ in packets]==[b"00dc",b"01wb"]*n
    assert all(s==4*48000//fps and avi[b:b+s]==bytes(s) for t,b,s in packets if t==b"01wb")
    assert all(avi[b:b+2]==b"\xff\xd8" and avi[b+s-2:b+s]==b"\xff\xd9" for t,b,s in packets if t==b"00dc")

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("nex","clip","unet","decoder","job","out"):
        ap.add_argument("--"+key,type=pathlib.Path,required=True)
    ap.add_argument("--prompt-file",type=pathlib.Path)
    ap.add_argument("--negative-file",type=pathlib.Path)
    ap.add_argument("--vocab",type=pathlib.Path)
    ap.add_argument("--merges",type=pathlib.Path)
    ap.add_argument("--fps",type=int,default=12)
    ap.add_argument("--max-frames",type=int,default=0,help="0 = all remaining; otherwise checkpoint after this many")
    ap.add_argument("--timeout",type=int,default=14400)
    ap.add_argument("--resume",action="store_true",help="require an existing job identity")
    a=ap.parse_args()
    assert a.max_frames>=0 and a.timeout>0
    exe=a.nex.resolve(strict=True)
    def unique(pairs):
        result={}
        for k,v in pairs:
            assert k not in result,"duplicate job key"
            result[k]=v
        return result
    assert a.job.stat().st_size<=65536
    job=json.loads(a.job.read_bytes(),object_pairs_hook=unique)
    assert isinstance(job,dict)
    from sd15_guidance_curve import schedule
    schedule(job)
    from sd15_conditioning_path import validate as validate_context
    validate_context(job)
    from sd15_camera_path import validate_motion_job
    validate_motion_job(job)
    assert job.get("kv_across_frames",0)==0,"cross-frame KV reuse is in-process only; use the batch renderer"
    from sd15_sequence_prompt import resolve_job
    job,prompt_identity=resolve_job(job,exe,a.prompt_file,a.negative_file,a.vocab,a.merges,a.timeout)
    raw=canonical(job)
    assert len(raw)<=65536
    fps=a.fps
    paths=[(a.clip.resolve(strict=True),CLIP_SHA,"clip-sd15.safetensors"),
           (a.unet.resolve(strict=True),UNET_SHA,"sd15-unet.safetensors"),
           (a.decoder.resolve(strict=True),DECODER_SHA,"taesd_decoder.safetensors")]
    for p,h,_ in paths: assert sha(p)==h,p
    git=lambda *args: subprocess.check_output(["git","-C",str(ROOT),*args],text=True).strip()
    assert not git("status","--porcelain","--untracked-files=no"),"tracked checkout must be clean"
    identity=dict(schema="nex-sequence-resume/1",source_commit=git("rev-parse","HEAD"),
                  binary_sha256=sha(exe),weights={target:h for _,h,target in paths},
                  job=job,fps=fps,platform=platform.platform())
    if prompt_identity is not None: identity["prompt_input"]=prompt_identity
    out=a.out.resolve()
    if a.resume: assert out.is_dir()
    else: out.mkdir(parents=True,exist_ok=False)
    with (out/"sequence.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity_path=out/"identity-state.json"
        if a.resume: assert load_state(identity_path,identity)=={"created":True}
        else: save_state(identity_path,identity,{"created":True})
        def run(d,*args):
            return measured([str(exe),*map(str,args)],d,a.timeout)
        with tempfile.TemporaryDirectory(prefix="preflight-",dir=out) as tmp:
            d=pathlib.Path(tmp); (d/"sd15-transition.json").write_bytes(raw)
            plan=json.loads(run(d,"run",TOOL,-2,fps)[0])
            from sd15_camera_path import verify_camera_manifest
            verify_camera_manifest(job,plan)
        n,w,h=plan["frames"],plan["width"],plan["height"]
        def produce(i,d):
            (d/"sd15-transition.json").write_bytes(raw)
            for p,_,target in paths: (d/target).symlink_to(p)
            expect=json.loads(run(d,"run",TOOL,-1,i)[0])
            verify_camera_manifest(job,expect,i)
            stdout,metrics=run(d,"run",TOOL,0,i)
            assert json.loads(stdout)==expect
            return d/"transition.png",metrics
        previous=load_state(out/"report-state.json",identity)
        if previous is not None:
            committed=load_state(out/"frames-state.json",identity)
            verify_prefix(out,committed,w,h,n,job)
            assert len(committed)==n and previous["frames"]==committed and previous["manifest"]==plan
            assert sha(out/"sequence.avi")==previous["avi_sha256"] and sha(out/"resonance.wav")==previous["wav_sha256"]
            check_video(out,n,fps)
            print(json.dumps(previous,indent=2))
            return
        state=advance(out,identity,n,w,h,produce,a.max_frames)
        if len(state)<n: return
        # Isolated finalization: existing committed frames are read-only inputs.
        with tempfile.TemporaryDirectory(prefix="finish-",dir=out) as tmp:
            d=pathlib.Path(tmp); (d/"sd15-transition.json").write_bytes(raw)
            for i in range(n): shutil.copyfile(frame_path(out,i),frame_path(d,i))
            assert json.loads(run(d,"run",TOOL,4,fps)[0])==plan
            run(d,"movie",".",fps,n,"sequence.avi")
            check_video(d,n,fps)
            for name in ("resonance.wav","sequence.avi"): commit_file(d/name,out/name)
        evaluated=sum("reused_from" not in r["metrics"] for r in state)
        assert evaluated==plan.get("evaluated_frames",n)
        report=dict(status="pass",scope="resumed frame-level render and AVI structure; no independent RGB parity or semantic quality claim",
                    manifest=plan,frames=state,evaluated_frames=evaluated,
                    actual_unet_calls=evaluated*plan["unet_calls"],
                    actual_clip_calls=plan.get("sequence_cold_clip_calls",evaluated*plan["clip_calls"]),
                    avi_sha256=sha(out/"sequence.avi"),wav_sha256=sha(out/"resonance.wav"))
        save_state(out/"report-state.json",identity,report)
        print(json.dumps(report,indent=2))

if __name__=="__main__": main()
