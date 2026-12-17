#!/usr/bin/env python3
"""Prompt-to-PNG reference launcher on an authorized execution host.

This is a temporary orchestration layer; tokenization uses approved local
packages and all neural computation is delegated to NEX. No network,
installation, model download, implicit fallback or background daemon.
"""
import argparse
from pathlib import Path
import signal
import sys
import tempfile
import subprocess

from klein_tokenizer import load_and_encode
from klein_prompt_plan import request,prepared,compile_job
from klein_prompt_assets import assets,require_unchanged
from creator_worker_process import invoke
from vision_io import ROOT,canonical,check_image,emit,exclusive,identity,parse,publish,read,require,save,sha,unchanged

ENTRY="tools/creator_klein_seeded.nex"
SOURCES=[ENTRY,"tools/klein_prompt.py","tools/klein_prompt_plan.py","tools/klein_prompt_assets.py",
         "tools/klein_tokenizer.py","tools/klein_checkpoint_audit.py","tools/flux2_vae_assets.py",
         "tools/pack_feature_major.py","tools/feature_major_bytes.py","tools/creator_worker_process.py"]

def prepare_job(out,raw,tokenizer,manifest):
    q=request(raw)
    p=load_and_encode(tokenizer,manifest,q["prompt"])
    p=prepared(canonical(p),q)
    job,plan=compile_job(q,p)
    with exclusive(out.absolute(),False):
        save(out/"request.json",q);save(out/"prepared.json",p)
        save(out/"job.json",job);save(out/"plan.json",plan)
    return plan

def open_job(out):
    q=request(read(out/"request.json",16384));p=prepared(read(out/"prepared.json",32768),q)
    job,plan=compile_job(q,p)
    unchanged(out/"job.json",job);unchanged(out/"plan.json",plan)
    return q,p,job,plan

def result_receipt(q,plan,run,png):
    return dict(schema="nex-klein-prompt-result/1",request_sha256=plan["request_sha256"],
                plan_sha256=sha(canonical(plan)),run_sha256=sha(canonical(run)),
                image=dict(path="image.png",mime_type="image/png",width=q["width"],height=q["height"],
                           bytes=len(png),sha256=check_image(png,q)),
                inference_executed=True,quality="unverified",
                scope="BF16 reference route; no FP8/RNG parity or visual quality claim")

def require_monolithic(out):
    target=out/"staged-run.json"
    require(not target.exists() and not target.is_symlink() and not any(out.glob("stage-*")),
            "staged job; use tools/klein_staged.py status/advance")

def inspect(out):
    require_monolithic(out)
    q,p,job,plan=open_job(out)
    result=out/"result.json"
    if not result.exists():
        require(not result.is_symlink() and all(not (out/name).exists() and not (out/name).is_symlink() for name in ("run.json","image.png")),
                "incomplete publication; retain attempt and use a new job")
        return dict(state="prepared",plan=plan,attempts=len(list(out.glob("attempt-*"))),
                    recovery="failed attempts are retained; no cross-call checkpoint resume in this route")
    run=parse(read(out/"run.json",2*1024*1024))
    require(run["plan_sha256"]==sha(canonical(plan)),"run plan differs")
    png=read(out/"image.png",q["budget"]["max_png_bytes"])
    receipt=result_receipt(q,plan,run,png)
    unchanged(result,receipt)
    return dict(state="rendered",receipt=receipt)

def render(out,binary,weights,manifest,vae_source,backend,reuse_static=False):
    out=out.absolute();binary=binary.resolve(strict=True)
    require(type(backend) is int and backend in (0,1,2),"invalid backend")
    require(type(reuse_static) is bool,"invalid static reuse option")
    with exclusive(out,True):
        require_monolithic(out)
        q,p,job,plan=open_job(out)
        for name in ("image.png","run.json","result.json"):
            path=out/name;require(not path.exists() and not path.is_symlink(),"output already exists; inspect existing job")
        runtime=identity(binary,SOURCES)
        paths,before,asset_report=assets(weights,manifest,vae_source)
        run=dict(schema="nex-klein-prompt-run/1",plan_sha256=sha(canonical(plan)),runtime=runtime,
                 assets=asset_report,backend=backend)
        if reuse_static:run["conditioning"]="static-projection/1"
        attempt=Path(tempfile.mkdtemp(dir=out,prefix="attempt-"))
        save(attempt/"run.json",run);save(attempt/"klein-seeded.json",job)
        for name,path in paths.items():(attempt/name).symlink_to(path)
        require_unchanged(before)
        proc=invoke([str(binary),"run",str(ROOT/ENTRY),"3" if reuse_static else "1",str(backend),"0"],attempt,q["budget"]["wall_seconds"])
        metrics={k:v for k,v in proc.items() if k not in ("stdout","stderr")}
        metrics.update(stdout_sha256=sha(proc["stdout"]),stderr_sha256=sha(proc["stderr"]))
        publish(attempt/"stdout.txt",proc["stdout"]);publish(attempt/"stderr.txt",proc["stderr"])
        save(attempt/"metrics.json",metrics)
        if proc["reason"] or proc["exit_code"]!=0:
            return dict(state="interrupted" if proc["reason"] else "failed",attempt=attempt.name,metrics=metrics)
        require(proc["stdout"].splitlines()==[b"NEX-KLEIN-SEEDED/1",b"END NEX-KLEIN-SEEDED/1"],"unexpected NEX completion record")
        require_unchanged(before)
        require(identity(binary,SOURCES)==runtime,"runtime changed during execution")
        png=read(attempt/"flux2.png",q["budget"]["max_png_bytes"])
        receipt=result_receipt(q,plan,run,png)
        # A partial publication is never certified; inspect reports only
        # a complete receipt. Do not replace files on a retry.
        save(out/"run.json",run);publish(out/"image.png",png);save(out/"result.json",receipt)
        return dict(state="rendered",receipt=receipt,metrics=metrics)

def terminate(signum,frame):
    raise KeyboardInterrupt

def main():
    p=argparse.ArgumentParser(description=__doc__);m=p.add_subparsers(dest="mode",required=True)
    s=m.add_parser("prepare");s.add_argument("request",type=Path);s.add_argument("--tokenizer",type=Path,required=True)
    s.add_argument("--tokenizer-manifest",type=Path,required=True);s.add_argument("--out",type=Path,required=True)
    s=m.add_parser("status");s.add_argument("--out",type=Path,required=True)
    s=m.add_parser("render");s.add_argument("--out",type=Path,required=True)
    for k in ("nex","weights","qwen-manifest","vae-source"):s.add_argument("--"+k,type=Path,required=True)
    s.add_argument("--backend",type=int,choices=(0,1,2),required=True);s.add_argument("--allow-render",action="store_true");s.add_argument("--reuse-static",action="store_true")
    a=p.parse_args();signal.signal(signal.SIGTERM,terminate)
    try:
        if a.mode=="prepare":
            result=prepare_job(a.out,read(a.request,16384),a.tokenizer,read(a.tokenizer_manifest,16384))
        elif a.mode=="status":
            with exclusive(a.out.absolute(),True):result=inspect(a.out)
        else:
            require(a.allow_render,"explicit operator render authorization required")
            result=render(a.out,a.nex,a.weights,read(a.qwen_manifest,16384),a.vae_source,a.backend,a.reuse_static)
        emit("klein_prompt",**result);return int(result.get("state") in ("failed","interrupted"))
    except KeyboardInterrupt:emit("interrupted");return 130
    except (OSError,ValueError,TypeError,KeyError,ImportError,OverflowError,RuntimeError,RecursionError,subprocess.SubprocessError) as exc:
        emit("error",detail=str(exc));return 1
if __name__=="__main__":sys.exit(main())
