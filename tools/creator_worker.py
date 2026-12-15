#!/usr/bin/env python3
"""Portable, headless assistant worker. Operator supplies trusted runtime/assets."""
import argparse
from pathlib import Path
import re
import sys
import signal
import tempfile
import subprocess

import creator_agent as agent
import vision
from creator_worker_process import invoke
from creator_worker_resources import inventory
from vision_io import canonical,check_image,digest,emit,exclusive,identity,parse,publish,read,require,save,sha,unchanged

SCHEMA="nex-creator-worker/1"
JOB=re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}\Z")
VARIANT=re.compile(r"image-0[1-4]\Z")
ROOT=Path(__file__).resolve().parents[1]

def envelope(raw):
    require(len(raw)<=16384,"worker request too large")
    q=parse(raw)
    require(type(q) is dict and set(q)=={"schema","job","request","budget"} and q["schema"]==SCHEMA,
            "invalid worker request")
    require(type(q["job"]) is str and JOB.fullmatch(q["job"]),"invalid job identifier")
    budget=q["budget"]
    require(type(budget) is dict and set(budget)=={"wall_seconds_per_call","max_matrix_mac","max_png_bytes"},
            "invalid budget fields")
    for k,lo,hi in (("wall_seconds_per_call",1,3600),("max_matrix_mac",1,10**18),
                    ("max_png_bytes",1,2*1024*1024)):
        require(type(budget[k]) is int and lo<=budget[k]<=hi,"invalid budget: "+k)
    request=canonical(q["request"])
    require(len(request)+1<=8192,"canonical agent file exceeds limit")
    require(len(canonical(q))+1<=16384,"canonical worker file exceeds limit")
    _,spec=agent.compile_request(request)
    require(spec["total_matrix_mac"]<=budget["max_matrix_mac"],"planned work exceeds MAC budget")
    return q,spec

def safe_job(root,name):
    require(type(name) is str and JOB.fullmatch(name),"invalid job identifier")
    path=root/name
    require(not path.is_symlink() and path.resolve().parent==root,"unsafe job directory")
    return path

def safe_child(parent,name):
    path=parent/name
    require(not path.is_symlink() and path.resolve().parent==parent,"unsafe child path")
    return path

def record(q,spec):
    return dict(schema=SCHEMA,request_sha256=sha(canonical(q)),project_sha256=spec["project_sha256"],
                plan=spec,execution_location="operator-authorized worker",quality="unverified")

class Worker:
    def __init__(self,workspace,binary=None,weights=None,tokenizer=None,allow_render=False):
        self.root=workspace.resolve(strict=True)
        require(self.root.is_dir(),"workspace must exist")
        self.binary=binary.resolve(strict=True) if binary else None
        self.weights=weights.resolve(strict=True) if weights else None
        self.tokenizer=tokenizer.resolve(strict=True) if tokenizer else None
        self.allow_render=allow_render

    def capabilities(self):
        return dict(schema=SCHEMA,executor=inventory(self.root),catalog=agent.capabilities(),
                    render_enabled=self.allow_render,configured_runtime=bool(self.binary),
                    configured_assets=bool(self.weights and self.tokenizer),
                    scope="configuration and observations only; probe actual assets/backend separately")

    def submit(self,raw):
        q,spec=envelope(raw);path=safe_job(self.root,q["job"]);r=record(q,spec)
        with exclusive(path,False):
            save(path/"request.json",q);save(path/"manifest.json",r)
        return dict(job=q["job"],state="planned",**r)

    def open(self,path):
        raw=read(path/"request.json",16384);q,spec=envelope(raw)
        require(q["job"]==path.name,"job identity differs")
        unchanged(path/"manifest.json",record(q,spec))
        return q,spec

    def child(self,path,q,mode,*extra):
        gallery=safe_child(path,"gallery")
        request=safe_child(path,"agent-request.json");raw=canonical(q["request"])+b"\n"
        require(len(raw)<=8192,"canonical request exceeds agent file limit")
        if request.exists():require(read(request,8192)==raw,"agent request differs")
        else:publish(request,raw)
        command=[sys.executable,"-B",str(ROOT/"tools/creator_agent.py"),mode]
        if mode!="status":
            require(self.binary and self.weights and self.tokenizer,"executor runtime/assets not configured")
            command.extend([str(request),"--nex",str(self.binary),"--weights",str(self.weights),"--tokenizer",str(self.tokenizer)])
        if mode!="probe":command.extend(["--out",str(gallery)])
        command.extend(extra)
        # Keep private, bounded diagnostics for each actual invocation.
        attempts=safe_child(path,"attempts");attempts.mkdir(exist_ok=True,mode=0o700)
        attempt=Path(tempfile.mkdtemp(prefix=mode+"-",dir=attempts))
        result=invoke(command,path,q["budget"]["wall_seconds_per_call"])
        metrics={k:v for k,v in result.items() if k not in ("stdout","stderr")}
        metrics["stdout_sha256"]=sha(result["stdout"]);metrics["stderr_sha256"]=sha(result["stderr"])
        metrics["attempt"]="attempts/"+attempt.name
        publish(attempt/"stdout.txt",result["stdout"]);publish(attempt/"stderr.txt",result["stderr"])
        save(attempt/"metrics.json",metrics)
        if result["reason"] or result["exit_code"]!=0:
            return dict(state="interrupted" if result["reason"] else "failed",metrics=metrics,
                        recovery="inspect status; do not assume any step committed or overwrite incomplete files")
        rows=result["stdout"].splitlines()
        require(bool(rows),"child returned no record")
        final=parse(rows[-1]);require(type(final) is dict,"invalid child result")
        require(final.get("event")==("probe" if mode=="probe" else "gallery_status"),"unexpected child event")
        return dict(state="verified" if mode=="probe" else "inspected",metrics=metrics,result=final)

    def operate(self,job,mode):
        path=safe_job(self.root,job)
        with exclusive(path,True):
            q,spec=self.open(path);gallery=safe_child(path,"gallery")
            if mode=="probe":
                result=self.child(path,q,"probe")
                if result["state"]=="verified":
                    p=result["result"]
                    require(p["project_sha256"]==spec["project_sha256"] and p["inference_capabilities"]["available"],
                            "probe failed or wrong project")
                    require(p["runtime"]["binary_sha256"]==digest(self.binary),"probe binary differs")
                    proof=dict(request_sha256=sha(canonical(q)),report=p)
                    # Immutable proof; differing runtime requires a new job.
                    target=path/"probe.json"
                    if target.exists():
                        old=parse(read(target,2*1024*1024))
                        require(old["request_sha256"]==proof["request_sha256"] and
                                old["report"]["runtime"]==p["runtime"] and old["report"]["weights"]==p["weights"] and
                                old["report"]["tokenizer"]==p["tokenizer"],"probe identity changed")
                    else:save(target,proof)
                return result
            if mode=="status":
                if not gallery.exists():return dict(state="planned",job=job,project_sha256=spec["project_sha256"])
                return self.child(path,q,"status")
            require(mode=="advance" and self.allow_render,"render not enabled by operator")
            proof=parse(read(path/"probe.json",2*1024*1024))
            require(proof["request_sha256"]==sha(canonical(q)) and
                    proof["report"]["project_sha256"]==spec["project_sha256"] and
                    proof["report"]["inference_capabilities"]["available"],"probe identity differs")
            require(self.binary and proof["report"]["runtime"]==identity(self.binary,vision.ENTRIES),"runtime identity changed")
            extra=["--max-steps","1","--variants","1"]
            if gallery.exists():extra.append("--resume")
            return self.child(path,q,"render",*extra)

    def export(self,job,variant):
        require(type(variant) is str and VARIANT.fullmatch(variant),"invalid variant")
        path=safe_job(self.root,job)
        with exclusive(path,True):
            q,spec=self.open(path)
            inspected=self.child(path,q,"status")
            require(inspected["state"]=="inspected","gallery status not verified")
            report=inspected["result"]
            require(report["project_sha256"]==spec["project_sha256"],"gallery project differs")
            match=[r for r in report["variants"] if r["id"]==variant and r["status"]=="rendered"]
            require(len(match)==1,"variant has no verified artifact")
            r=match[0];gallery=safe_child(path,"gallery");d=safe_child(gallery,variant)
            require(r["image"]==variant+"/sd15.png","unexpected artifact path")
            png=read(safe_child(d,"sd15.png"),q["budget"]["max_png_bytes"])
            row=next(x for x in spec["variants"] if x["id"]==variant)
            require(check_image(png,row["job"])==r["png_sha256"],"artifact differs")
            exports=safe_child(path,"exports")
            exports.mkdir(exist_ok=True,mode=0o700)
            dest=safe_child(exports,variant+".png")
            receipt=dict(schema="nex-creator-artifact/1",job=job,variant=variant,
                         mime_type="image/png",relative_path="exports/"+dest.name,bytes=len(png),
                         sha256=sha(png),project_sha256=spec["project_sha256"],quality="unverified",
                         delivery="operator or assistant host must transfer verified file")
            if dest.exists():require(read(dest,len(png))==png,"existing export differs")
            else:publish(dest,png)
            proof=safe_child(exports,variant+".json")
            if proof.exists():unchanged(proof,receipt)
            else:save(proof,receipt)
            return receipt

def terminate(signum,frame):
    raise KeyboardInterrupt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True)
    for k in ("nex","weights","tokenizer"):p.add_argument("--"+k,type=Path)
    p.add_argument("--allow-render",action="store_true")
    sub=p.add_subparsers(dest="mode",required=True)
    sub.add_parser("capabilities")
    s=sub.add_parser("submit");s.add_argument("request",type=Path)
    for name in ("probe","advance","status","export"):
        s=sub.add_parser(name);s.add_argument("job")
        if name=="export":s.add_argument("variant")
    a=p.parse_args()
    signal.signal(signal.SIGTERM,terminate)
    try:
        w=Worker(a.workspace,a.nex,a.weights,a.tokenizer,a.allow_render)
        if a.mode=="capabilities":result=w.capabilities()
        elif a.mode=="submit":result=w.submit(read(a.request,16384))
        elif a.mode=="export":result=w.export(a.job,a.variant)
        else:result=w.operate(a.job,a.mode)
        emit("worker_result",**result)
        return 1 if result.get("state") in ("failed","interrupted") else 0
    except KeyboardInterrupt:emit("interrupted");return 130
    except (OSError,ValueError,TypeError,KeyError,OverflowError,RecursionError,subprocess.SubprocessError) as exc:
        emit("error",detail=str(exc));return 1
if __name__=="__main__":sys.exit(main())
