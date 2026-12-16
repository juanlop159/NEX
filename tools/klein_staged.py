#!/usr/bin/env python3
"""Advance one modern image stage on an authorized executor; never a daemon."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

from klein_prompt import open_job,SOURCES as PROMPT_SOURCES
from klein_prompt_assets import assets,require_unchanged,stamp
from klein_packed_assets import prepare as verify_packed
from klein_stage_packed import augment
from klein_stage_codec import spec,stream_to_tensor,inspect_tensor,stdout_limit,START,END
from klein_stage_process import invoke_stage
from klein_stage_storage import plan as storage_plan
from klein_work_plan import plan as work_plan
from klein_stage_session import AssetSession,run_batch
from vision_io import ROOT,canonical,check_image,digest,emit,exclusive,identity,parse,publish,read,require,save,sha,unchanged

ENTRY="tools/creator_klein_stage.nex"
SOURCES=[*PROMPT_SOURCES,ENTRY,"tools/klein_staged.py","tools/klein_stage_codec.py","tools/klein_stage_process.py","tools/klein_stage_storage.py","tools/klein_stage_session.py","tools/klein_stage_packed.py","tools/klein_packed_assets.py","tools/klein_work_plan.py"]
RUN="staged-run.json"

def sync_dir(path):
    fd=os.open(path,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

def stage_name(i):return f"stage-{i:03}"
def data_name(shape):return "tensor.f64" if shape else "image.png"

def artifact(path,q,shape):
    if shape:return inspect_tensor(path,shape)
    png=read(path,q["budget"]["max_png_bytes"])
    return dict(kind="png",bytes=len(png),sha256=check_image(png,q),width=q["width"],height=q["height"])

def receipt(plan,run,i,previous,info):
    return dict(schema="nex-klein-stage-receipt/1",plan_sha256=sha(canonical(plan)),
                run_sha256=sha(canonical(run)),stage=i,previous_receipt_sha256=previous,
                artifact=info,quality="unverified")

def chain(out,q,job,plan):
    require(all(not (out/name).exists() and not (out/name).is_symlink()
                for name in ("run.json","image.png","result.json")),"monolithic and staged routes cannot share a job")
    dirs=sorted(out.glob("stage-*"));steps=job["klein"]["steps"]
    require(len(dirs)<=steps+2,"unexpected stage directory count")
    target=out/RUN
    if not target.exists():
        require(not target.is_symlink() and not dirs,"stage run identity missing")
        return None,[]
    run=parse(read(target,2*1024*1024))
    keys={"schema","plan_sha256","runtime","assets","backend"}
    require(type(run) is dict and keys<=set(run)<=keys|{"reader","attention","conditioning","weights_layout"} and
            ("reader" not in run or run["reader"]=="span-f64/1") and
            ("attention" not in run or run["attention"]=="valid-prefix/1") and
            ("conditioning" not in run or run["conditioning"]=="projected-context/1") and
            ("weights_layout" not in run or run["weights_layout"]=="feature-major/1") and
            run["schema"]=="nex-klein-stage-run/1" and run["plan_sha256"]==sha(canonical(plan)) and
            type(run["backend"]) is int and run["backend"] in (0,1,2),"invalid staged run")
    unchanged(target,run)
    previous=None;records=[]
    for i,path in enumerate(dirs):
        require(path.name==stage_name(i) and path.is_dir() and not path.is_symlink(),"noncontiguous or unsafe stage")
        shape=spec(job,i,"conditioning" in run);name=data_name(shape)
        require({x.name for x in path.iterdir()}=={name,"receipt.json"},"unexpected committed stage files")
        info=artifact(path/name,q,shape)
        rec=receipt(plan,run,i,previous,info);unchanged(path/"receipt.json",rec)
        previous=sha(canonical(rec));records.append(rec)
    return run,records

def status(out):
    q,p,job,plan=open_job(out);run,records=chain(out,q,job,plan)
    total=job["klein"]["steps"]+2;n=len(records)
    if n==total:
        return dict(state="rendered",completed=n,total=total,receipt=records[-1],
                    image=stage_name(n-1)+"/image.png",quality="unverified")
    return dict(state="paused" if n else "prepared",completed=n,total=total,
                next_stage=n,attempts=len(list(out.glob("attempt-stage-*"))),plan_sha256=sha(canonical(plan)))

def audit_assets(weights,manifest,vae_source,packed):
    base=assets(weights,manifest,vae_source)
    return augment(weights,base,verify_packed,stamp,require_unchanged) if packed else base

def advance(out,binary,weights,manifest,vae_source,backend,max_job_bytes=None,fast_reader=False,valid_prefix=False,projected=False,packed=False,max_stage_macs=None):
    out=out.absolute();binary=binary.resolve(strict=True)
    require(type(backend) is int and backend in (0,1,2),"invalid backend")
    require(type(fast_reader) is bool and type(valid_prefix) is bool and type(projected) is bool and type(packed) is bool,"invalid optimization option")
    with exclusive(out,True):
        return _advance_locked(out,binary,weights,manifest,vae_source,backend,max_job_bytes,fast_reader,valid_prefix,projected,packed,None,max_stage_macs)

def _advance_locked(out,binary,weights,manifest,vae_source,backend,max_job_bytes,fast_reader,valid_prefix,projected,packed,session,max_stage_macs=None):
    q,p,job,plan=open_job(out);old,records=chain(out,q,job,plan)
    stage=len(records);steps=job["klein"]["steps"]
    if stage==steps+2:return status(out)
    if old is not None:
        require(backend==old["backend"],"backend differs from recorded run")
        require(fast_reader==("reader" in old),"reader differs from recorded run")
        require(valid_prefix==("attention" in old),"attention differs from recorded run")
        require(projected==("conditioning" in old),"projected context mode differs from recorded run")
        require(packed==("weights_layout" in old),"packed weight mode differs from recorded run")
    # Admission is an operator-side resource control, not model identity.
    # Refuse before hashing gigabytes of assets or creating an attempt.
    if max_job_bytes is not None:
        budget=storage_plan(out,job,q,stage,max_job_bytes,projected)
        if not budget["next_stage_admitted"]:
            return dict(state="storage-refused",completed=stage,storage=budget)
    if max_stage_macs is not None:
        budget=work_plan(job,q["budget"]["wall_seconds"],stage,valid_prefix,projected,max_stage_macs,backend)
        if not budget["next_stage_admitted"]:
            return dict(state="work-refused",completed=stage,work=budget)
    runtime=identity(binary,SOURCES)
    paths,before,asset_report=audit_assets(weights,manifest,vae_source,packed) if session is None else session.get()
    run=dict(schema="nex-klein-stage-run/1",plan_sha256=sha(canonical(plan)),runtime=runtime,
             assets=asset_report,backend=backend)
    if fast_reader:run["reader"]="span-f64/1"
    if valid_prefix:run["attention"]="valid-prefix/1"
    if projected:run["conditioning"]="projected-context/1"
    if packed:run["weights_layout"]="feature-major/1"
    target=out/RUN
    if old is None:save(target,run)
    else:require(old==run,"runtime, assets or backend differ from recorded run")
    attempt=Path(tempfile.mkdtemp(dir=out,prefix="attempt-stage-"))
    save(attempt/"klein-seeded.json",job);save(attempt/"run.json",run)
    for name,path in paths.items():(attempt/name).symlink_to(path)
    if 1<=stage<=steps:(attempt/("projected.f64" if projected else "context.f64")).symlink_to(out/stage_name(0)/"tensor.f64")
    if stage>=2:(attempt/"latent.f64").symlink_to(out/stage_name(stage-1)/"tensor.f64")
    require_unchanged(before)
    if session is not None:session.check()
    shape=spec(job,stage,projected)
    proc=invoke_stage([str(binary),"run",str(ROOT/ENTRY),str(1+2*int(fast_reader)+4*int(valid_prefix)+8*int(projected)+16*int(packed)),str(backend),str(stage)],
                      attempt,q["budget"]["wall_seconds"],stdout_limit(shape))
    proc.update(stdout_sha256=digest(attempt/"stdout.txt"),stderr_sha256=digest(attempt/"stderr.txt"))
    save(attempt/"metrics.json",proc)
    if proc["reason"] or proc["exit_code"]!=0:
        return dict(state="interrupted" if proc["reason"] else "failed",stage=stage,completed=stage,
                    attempt=attempt.name,metrics=proc)
    require_unchanged(before)
    if session is not None:session.check()
    require(identity(binary,SOURCES)==runtime,"runtime changed during stage")
    # Recheck all prior committed files, not just the most recent latent.
    active,after=chain(out,q,job,plan)
    require(active==run and after==records,"run identity or prior stages changed")
    commit=attempt/"commit";commit.mkdir(mode=0o700)
    name=data_name(shape)
    if shape:
        with (attempt/"stdout.txt").open("rb") as f:info=stream_to_tensor(f,commit/name,shape)
    else:
        require(read(attempt/"stdout.txt",4096)==START+END,"unexpected decoder completion record")
        png=read(attempt/"flux2.png",q["budget"]["max_png_bytes"]);check_image(png,q);publish(commit/name,png)
        info=artifact(commit/name,q,shape)
    require(artifact(commit/name,q,shape)==info,"stage artifact differs")
    previous=sha(canonical(records[-1])) if records else None
    rec=receipt(plan,run,stage,previous,info);save(commit/"receipt.json",rec)
    sync_dir(commit)
    require_unchanged(before)
    if session is not None:session.check()
    dest=out/stage_name(stage)
    require(not dest.exists() and not dest.is_symlink(),"stage already exists")
    # Same-filesystem directory rename is the commit boundary. No
    # partial tensor/receipt pair appears in the committed prefix.
    os.rename(commit,dest);sync_dir(out);sync_dir(attempt)
    return dict(status(out),metrics=proc)

def advance_many(out,binary,weights,manifest,vae_source,backend,max_job_bytes=None,fast_reader=False,valid_prefix=False,projected=False,max_stages=1,packed=False,max_stage_macs=None):
    require(type(max_stages) is int and 1<=max_stages<=6,"batch stage count must be 1..6")
    if max_stages==1:
        return advance(out,binary,weights,manifest,vae_source,backend,max_job_bytes,fast_reader,valid_prefix,projected,packed,max_stage_macs)
    out=out.absolute();binary=binary.resolve(strict=True)
    require(type(backend) is int and backend in (0,1,2),"invalid backend")
    require(type(fast_reader) is bool and type(valid_prefix) is bool and type(projected) is bool and type(packed) is bool,"invalid optimization option")
    session=AssetSession(weights,manifest,vae_source,lambda w,m,v:audit_assets(w,m,v,packed),require_unchanged)
    with exclusive(out,True):
        return run_batch(max_stages,session,lambda:_advance_locked(out,binary,weights,manifest,vae_source,backend,max_job_bytes,fast_reader,valid_prefix,projected,packed,session,max_stage_macs))

def terminate(signum,frame):raise KeyboardInterrupt

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="mode",required=True)
    s=sub.add_parser("status");s.add_argument("--out",type=Path,required=True)
    s=sub.add_parser("storage-plan");s.add_argument("--out",type=Path,required=True);s.add_argument("--max-job-bytes",type=int,required=True);s.add_argument("--projected-context",action="store_true")
    s=sub.add_parser("work-plan");s.add_argument("--out",type=Path,required=True);s.add_argument("--max-stage-macs",type=int);s.add_argument("--backend",type=int,choices=(0,1,2));s.add_argument("--valid-prefix",action="store_true");s.add_argument("--projected-context",action="store_true")
    s=sub.add_parser("advance");s.add_argument("--out",type=Path,required=True);s.add_argument("--max-job-bytes",type=int);s.add_argument("--max-stages",type=int,choices=range(1,7),default=1);s.add_argument("--max-stage-macs",type=int)
    for k in ("nex","weights","qwen-manifest","vae-source"):s.add_argument("--"+k,type=Path,required=True)
    s.add_argument("--backend",type=int,choices=(0,1,2),required=True);s.add_argument("--allow-render",action="store_true");s.add_argument("--fast-reader",action="store_true");s.add_argument("--valid-prefix",action="store_true");s.add_argument("--projected-context",action="store_true");s.add_argument("--packed-weights",action="store_true")
    a=p.parse_args();signal.signal(signal.SIGTERM,terminate)
    try:
        if a.mode=="status":
            with exclusive(a.out.absolute(),True):r=status(a.out)
        elif a.mode=="storage-plan":
            with exclusive(a.out.absolute(),True):
                q,_,job,record=open_job(a.out.absolute());old,records=chain(a.out.absolute(),q,job,record)
                projected=("conditioning" in old) if old is not None else a.projected_context
                require(not a.projected_context or projected,"projected context mode differs from recorded run")
                r=storage_plan(a.out.absolute(),job,q,len(records),a.max_job_bytes,projected)
        elif a.mode=="work-plan":
            with exclusive(a.out.absolute(),True):
                q,_,job,record=open_job(a.out.absolute());old,records=chain(a.out.absolute(),q,job,record)
                prefix=("attention" in old) if old is not None else a.valid_prefix
                projected=("conditioning" in old) if old is not None else a.projected_context
                require((not a.valid_prefix or prefix) and (not a.projected_context or projected),"work plan modes differ from recorded run")
                backend=old["backend"] if old is not None else (0 if a.backend is None else a.backend)
                require(a.backend is None or a.backend==backend,"work plan backend differs from recorded run")
                r=work_plan(job,q["budget"]["wall_seconds"],len(records),prefix,projected,a.max_stage_macs,backend)
        else:
            require(a.allow_render,"explicit operator render authorization required")
            r=advance_many(a.out,a.nex,a.weights,read(a.qwen_manifest,16384),a.vae_source,a.backend,a.max_job_bytes,a.fast_reader,a.valid_prefix,a.projected_context,a.max_stages,a.packed_weights,a.max_stage_macs)
        emit("klein_staged",**r);return int(r.get("state") in ("failed","interrupted","storage-refused","work-refused"))
    except KeyboardInterrupt:emit("interrupted");return 130
    except (OSError,ValueError,TypeError,KeyError,OverflowError,RuntimeError,RecursionError,subprocess.SubprocessError) as exc:
        emit("error",detail=str(exc));return 1
if __name__=="__main__":sys.exit(main())
