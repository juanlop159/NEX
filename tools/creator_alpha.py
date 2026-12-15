#!/usr/bin/env python3
"""Local experimental creator: plan, render/resume a seed gallery, verify artifacts."""
import argparse
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace
import vision
from vision_capabilities import require_capabilities
from creator_alpha_plan import project,job_bytes
from vision_io import (HOST,canonical,emit,exclusive,identity,parse,publish,read,require,save,sha,unchanged)

def manifest(root,raw,spec,resume):
    if resume:
        require(read(root/"project.json",8192)==raw,"project bytes changed")
        unchanged(root/"plan.json",spec)
    else:
        publish(root/"project.json",raw)
        save(root/"plan.json",spec)

def inspect_variant(root,row,policy):
    d=root/row["id"];job=row["job"];total=job["steps"]
    if not d.exists() and not d.is_symlink():
        return dict(id=row["id"],status="pending",committed=0,total=total)
    require(d.is_dir() and not d.is_symlink(),"invalid variant directory")
    raw=read(d/"job.json",4096)
    require(raw==job_bytes(row),"variant job differs")
    base=parse(read(d/"input.json",2*1024*1024))
    require(base==dict(schema="nex-vision-input/1",job_sha256=row["job_sha256"],**policy),"variant input identity differs")
    unchanged(d/"vision.json",{k:job[k] for k in vision.NUMERIC})
    if not (d/"tokens.json").exists():
        require(not list(d.glob("step-*.json")) and not (d/"result.json").exists() and not (d/"sd15.png").exists(),"missing tokens")
        return dict(id=row["id"],status="paused",committed=0,total=total)
    ids=parse(read(d/"tokens.json",8192))
    require(type(ids) is dict and set(ids)=={"positive","negative"},"invalid token record")
    for seq in ids.values():
        require(type(seq) is list and len(seq)==77 and all(type(x) is int and 0<=x<49408 for x in seq),"invalid tokens")
        require(seq[0]==49406 and 49406 not in seq[1:] and 49407 in seq and all(x==49407 for x in seq[seq.index(49407):]),"invalid token boundaries")
    key=sha(canonical(dict(input=base,tokens=ids)))
    count,final,_=vision.prefix(d,key,total,job["width"]*job["height"]//16)
    result=d/"result.json"
    if not result.exists():
        require(not (d/"sd15.png").exists() or count==total,"premature image")
        return dict(id=row["id"],status="paused",committed=count,total=total)
    require(count==total,"result without all steps")
    r=vision.finish(d,job,key,final,read(d/"sd15.png",2*1024*1024))
    unchanged(result,r)
    return dict(id=row["id"],status="rendered",committed=count,total=total,
                image=f"{row['id']}/sd15.png",png_sha256=r["png_sha256"],identity=key)

def inspect(root,spec):
    policy=parse(read(root/"render-policy.json",2*1024*1024))
    require(type(policy) is dict and set(policy)=={"runtime","weights","tokenizer","audit"} and policy["weights"]==vision.WEIGHTS and policy["tokenizer"]==vision.TOKENIZER and type(policy["audit"]) is bool,"invalid gallery runtime policy")
    rows=[inspect_variant(root,row,policy) for row in spec["variants"]]
    return dict(schema="nex-creator-alpha-status/1",project_sha256=spec["project_sha256"],
                all_rendered=all(r["status"]=="rendered" for r in rows),
                variants=rows,quality="unverified",scope="stored artifact integrity, not current runtime or asset verification")

def render(a,raw,spec):
    root=a.out.absolute()
    binary=a.nex.resolve(strict=True)
    require_capabilities(binary)
    policy=dict(runtime=identity(binary,vision.ENTRIES),weights=vision.WEIGHTS,tokenizer=vision.TOKENIZER,audit=a.audit)
    with exclusive(root,a.resume):
        manifest(root,raw,spec,a.resume)
        if a.resume:unchanged(root/"render-policy.json",policy)
        else:save(root/"render-policy.json",policy)
        # Lock binds gallery writers. Each Vision child has its own lock and identity checks.
        before=inspect(root,spec)
        remaining=a.variants
        for row,status in zip(spec["variants"],before["variants"]):
            if status["status"]=="rendered":
                continue
            if remaining==0:break
            d=root/row["id"]
            v=SimpleNamespace(out=d,nex=a.nex,weights=a.weights,tokenizer=a.tokenizer,
                              resume=status["status"]!="pending",audit=a.audit,max_steps=a.max_steps)
            payload=job_bytes(row)
            require(identity(binary,vision.ENTRIES)==policy["runtime"],"runtime changed between variants")
            vision.render(v,payload,*vision.plan(payload))
            require(identity(binary,vision.ENTRIES)==policy["runtime"],"runtime changed between variants")
            remaining-=1
        return inspect(root,spec)

def main():
    p=argparse.ArgumentParser(description=__doc__);m=p.add_subparsers(dest="mode",required=True)
    for name in ("plan","render","status"):
        s=m.add_parser(name)
        if name in ("plan","render"):s.add_argument("project",type=Path)
        if name!="plan":s.add_argument("--out",type=Path,required=True)
        if name=="render":
            s.add_argument("--weights",type=Path,required=True);s.add_argument("--tokenizer",type=Path,required=True)
            s.add_argument("--nex",type=Path,default=HOST);s.add_argument("--resume",action="store_true")
            s.add_argument("--audit",action="store_true");s.add_argument("--max-steps",type=int,choices=range(1,33),default=32)
            s.add_argument("--variants",type=int,choices=range(1,5),default=1)
    a=p.parse_args()
    signal.signal(signal.SIGTERM,vision.interrupted)
    try:
        if a.mode=="status":
            with exclusive(a.out.absolute(),True):
                raw=read(a.out/"project.json",8192);spec=project(raw)
                manifest(a.out,raw,spec,True);emit("gallery_status",**inspect(a.out,spec))
        else:
            raw=read(a.project,8192);spec=project(raw)
            if a.mode=="plan":emit("gallery_plan",**spec)
            else:emit("gallery_status",**render(a,raw,spec))
    except KeyboardInterrupt:
        emit("interrupted",recovery="resume identical project and assets");return 130
    except (OSError,ValueError,TypeError,KeyError,OverflowError,RecursionError,subprocess.SubprocessError) as exc:
        emit("error",detail=str(exc));return 1
    return 0
if __name__=="__main__":sys.exit(main())
