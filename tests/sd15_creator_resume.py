#!/usr/bin/env python3
"""Resumable SD15 image integration; Python orchestrates only.
All encoder, denoiser, scheduler and decoder operations execute in NEX.
Local trusted files, no network or model redistribution."""
import argparse,json,math,os,pathlib,struct,subprocess,tempfile,time
from sd15_journey_resume import canonical,hash_state,save_state,load_state,segment,LIMIT
from sd15_spatial_check import digest,SHA as UNET_SHA
from clip_sd15_check import SHA as CLIP_SHA
from taesd_check import ROOT,SHA as DECODER_SHA
from sd15_prompt_input import tokenize_prompt
from sd15_adaptive_cuts import AdaptiveCuts,next_target

def command(prefix,args,cwd,work,timeout,label):
    fd,name=tempfile.mkstemp(dir=work,prefix=label+"-",suffix=".log")
    log=pathlib.Path(name)
    with os.fdopen(fd,"wb") as f:
        p=subprocess.Popen([*prefix,*map(str,args)],cwd=cwd,stdout=f,stderr=subprocess.STDOUT)
        try: rc=p.wait(timeout=timeout)
        except BaseException: p.kill(); p.wait(); raise
    assert rc==0,f"{label} failed: {log}"
    assert log.stat().st_size<=LIMIT
    return log.read_text(),log.name

def pair(raw):
    assert len(raw)<=LIMIT
    lines=iter(raw.splitlines()); assert next(lines)=="NEX-SD-PAIR/1"
    def vector():
        size=int(next(lines)); assert 0<=size<=1048576
        result=[float(next(lines)) for _ in range(size)]
        assert all(math.isfinite(v) and abs(v)<=1e100 for v in result); return result
    x,ctx=vector(),vector()
    assert next(lines)=="END NEX-SD-PAIR/1" and next(lines,None) is None
    return x,ctx

def drive(prefix,cwd,work,identity,steps,latent_count,context_count,segment_stages,timeout,max_segments,state_dir=None,cuts=None,context_width=768):
    """Commit initialization and each stage/step separately. No neural arithmetic."""
    if cuts is not None:
        assert context_width>0 and context_count%context_width==0
        assert 1<=context_count//context_width<=77
    checkpoint=(state_dir if state_dir is not None else work)/"trajectory.json"
    state=load_state(checkpoint,identity)
    if state is None:
        raw,log=command(prefix,[0],cwd,work,timeout,"init")
        x,ctx=pair(raw); assert len(x)==latent_count and len(ctx)==context_count
        state=dict(step=0,initial_latent=x,latent=x,context=ctx,unet=None,history=[])
        save_state(checkpoint,identity,state)
    assert len(state["initial_latent"])==len(state["latent"])==latent_count and len(state["context"])==context_count
    assert 0<=state["step"]<=steps and len(state["history"])==state["step"]
    completed=0
    while state["step"]<steps and (max_segments==0 or completed<max_segments):
        step=state["step"]; current=state["unet"]
        (cwd/"latent.json").write_bytes(canonical(state["latent"]))
        (cwd/"context.json").write_bytes(canonical(state["context"]))
        done=current[0] if current is not None else 0
        if done<32:
            target=next_target(cuts,context_count//context_width,done,segment_stages)
            new,stats=segment([*prefix,"1",str(step),str(steps)],cwd,target,current,work,timeout,compact=True)
            state["unet"]=new
            event=dict(status="stage_complete",step=step,**stats)
        else:
            (cwd/"unet-state.json").write_bytes(canonical(current))
            raw,log=command(prefix,[2,step,steps],cwd,work,timeout,"ddim")
            x,empty=pair(raw); assert len(x)==latent_count and not empty
            state["history"].append(dict(step=step,epsilon_sha256=hash_state(current[3]),latent_sha256=hash_state(x),
                                         stage_trace=current[7],epsilon=current[3],latent=x,update_log=log))
            state["latent"]=x; state["step"]+=1; state["unet"]=None
            event=dict(status="step_complete",step=state["step"],log=log)
        save_state(checkpoint,identity,state); completed+=1
        print(json.dumps(dict(event,state_sha256=hash_state(state))),flush=True)
    return state

def drive_guided(prefix,cwd,work,identity,steps,latent_count,positive_count,negative_count,segment_stages,timeout,max_segments,state_dir=None,cuts=None,context_width=768):
    """Two branches, negative first, then positive. Persist each cut and update.
    No CFG arithmetic in Python; mode 6 performs guidance and DDIM in NEX."""
    assert 1<identity["guidance"]<=30 and 2<=steps<=32
    if cuts is not None:
        assert context_width>0 and positive_count%context_width==negative_count%context_width==0
        assert 1<=positive_count//context_width<=77 and 1<=negative_count//context_width<=77
    checkpoint=(state_dir if state_dir is not None else work)/"trajectory.json"; state=load_state(checkpoint,identity)
    if state is None:
        raw,log=command(prefix,[0],cwd,work,timeout,"init-positive")
        x,ctx=pair(raw); assert len(x)==latent_count and len(ctx)==positive_count
        state=dict(step=0,initial_latent=x,latent=x,context=ctx,negative_context=None,
                   negative_epsilon=None,negative_trace=None,unet=None,history=[])
        save_state(checkpoint,identity,state)
    if state["negative_context"] is None:
        raw,log=command(prefix,[4],cwd,work,timeout,"init-negative")
        empty,ctx=pair(raw); assert not empty and len(ctx)==negative_count
        state["negative_context"]=ctx
        save_state(checkpoint,identity,state)
    assert len(state["initial_latent"])==len(state["latent"])==latent_count
    assert len(state["context"])==positive_count and len(state["negative_context"])==negative_count
    assert 0<=state["step"]<=steps and len(state["history"])==state["step"]
    assert (state["negative_epsilon"] is None)==(state["negative_trace"] is None)
    completed=0
    while state["step"]<steps and (max_segments==0 or completed<max_segments):
        step=state["step"]; current=state["unet"]; negative=state["negative_epsilon"] is None
        (cwd/"latent.json").write_bytes(canonical(state["latent"]))
        (cwd/"context.json").write_bytes(canonical(state["negative_context"] if negative else state["context"]))
        done=current[0] if current is not None else 0
        if done<32:
            positions=(negative_count if negative else positive_count)//context_width
            target=next_target(cuts,positions,done,segment_stages)
            mode=5 if negative else 1
            new,stats=segment([*prefix,str(mode),str(step),str(steps)],cwd,target,current,work,timeout,compact=True)
            state["unet"]=new
            if negative and target==32:
                assert len(new[3])==latent_count and len(new[7])==96 and not new[5]
                state["negative_epsilon"]=new[3]; state["negative_trace"]=new[7]; state["unet"]=None
            event=dict(status="stage_complete",step=step,branch="negative" if negative else "positive",**stats)
        else:
            assert not negative and len(state["negative_epsilon"])==latent_count and len(state["negative_trace"])==96
            (cwd/"unet-state.json").write_bytes(canonical(current))
            (cwd/"epsilon-negative.json").write_bytes(canonical(state["negative_epsilon"]))
            raw,log=command(prefix,[6,step,steps],cwd,work,timeout,"cfg-ddim")
            x,e=pair(raw); assert len(x)==len(e)==latent_count
            state["history"].append(dict(step=step,epsilon_sha256=hash_state(e),latent_sha256=hash_state(x),
                epsilon=e,latent=x,stage_trace=current[7],positive_epsilon=current[3],
                positive_epsilon_sha256=hash_state(current[3]),negative_epsilon=state["negative_epsilon"],
                negative_epsilon_sha256=hash_state(state["negative_epsilon"]),negative_stage_trace=state["negative_trace"],update_log=log))
            state["latent"]=x; state["step"]+=1; state["unet"]=None
            state["negative_epsilon"]=None; state["negative_trace"]=None
            event=dict(status="step_complete",step=state["step"],log=log)
        save_state(checkpoint,identity,state); completed+=1
        print(json.dumps(dict(event,state_sha256=hash_state(state))),flush=True)
    return state

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("clip","unet","decoder","nex","work"):
        p.add_argument("--"+name,type=pathlib.Path,required=True)
    p.add_argument("--state-dir",type=pathlib.Path,help="existing dedicated durable directory for authoritative trajectory and lock")
    p.add_argument("--resume-only",action="store_true",help="refuse if no committed trajectory is present")
    p.add_argument("--seed",type=int,default=17); p.add_argument("--steps",type=int,choices=range(2,33),default=2)
    inputs=p.add_mutually_exclusive_group()
    inputs.add_argument("--ids",type=int,nargs="+")
    inputs.add_argument("--prompt-file",type=pathlib.Path)
    p.add_argument("--negative-file",type=pathlib.Path)
    p.add_argument("--vocab",type=pathlib.Path)
    p.add_argument("--merges",type=pathlib.Path)
    p.add_argument("--latent-side",type=int,choices=(8,16),default=8)
    p.add_argument("--guidance",type=float,default=1)
    p.add_argument("--guidance-rescale",type=float,default=0)
    p.add_argument("--negative-ids",type=int,nargs="+")
    p.add_argument("--segment-stages",type=int,choices=range(1,9),default=1)
    p.add_argument("--segment-mac-limit",type=int,help="opt-in adaptive cut MAC upper bound")
    p.add_argument("--snapshot-values-limit",type=int,help="opt-in adaptive cut logical numeric field bound")
    p.add_argument("--max-segments",type=int,default=0,help="0 = run remaining; positive = stop after committed segments")
    p.add_argument("--timeout",type=int,default=1800)
    a=p.parse_args(); assert a.timeout>0 and a.max_segments>=0 and 1<=a.seed<2147483647
    assert 1<=a.guidance<=30
    assert 0<=a.guidance_rescale<=1 and (not a.guidance_rescale or a.guidance>1)
    if (a.segment_mac_limit is None)!=(a.snapshot_values_limit is None):
        p.error("adaptive cuts require both budget flags")
    if a.segment_mac_limit is not None:
        assert 1<=a.segment_mac_limit<=100000000000 and 1<=a.snapshot_values_limit<=4194304
    clip,unet,decoder,exe,work=(getattr(a,n).resolve() for n in ("clip","unet","decoder","nex","work"))
    prompt_proof=None
    if a.prompt_file is not None:
        if a.negative_ids is not None or a.vocab is None or a.merges is None:
            p.error("--prompt-file requires --vocab and --merges; use --negative-file, not --negative-ids")
        a.ids,a.negative_ids,prompt_proof=tokenize_prompt(exe,a.prompt_file,a.negative_file,a.vocab,a.merges,a.timeout)
    else:
        if any(v is not None for v in (a.negative_file,a.vocab,a.merges)):
            p.error("prompt assets require --prompt-file")
        if a.ids is None: a.ids=[49406,3306,1002,49407]
        if a.negative_ids is None: a.negative_ids=[49406,49407]
    assert 1<=len(a.ids)<=77 and all(0<=v<49408 for v in a.ids)
    assert 1<=len(a.negative_ids)<=77 and all(0<=v<49408 for v in a.negative_ids)
    assert digest(clip)==CLIP_SHA and digest(unet)==UNET_SHA and digest(decoder)==DECODER_SHA
    identity=dict(schema="nex-sd15-creator-resume/1",source_commit=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                  binary_sha256=digest(exe),clip_sha256=CLIP_SHA,unet_sha256=UNET_SHA,decoder_sha256=DECODER_SHA,
                  seed=a.seed,ids=a.ids,steps=a.steps,guidance=a.guidance,latent_side=a.latent_side)
    if a.guidance_rescale: identity["guidance_rescale"]=a.guidance_rescale
    if a.guidance!=1 or prompt_proof is not None: identity["negative_ids"]=a.negative_ids
    if prompt_proof is not None: identity["prompt_provenance"]=prompt_proof
    state_dir=work if a.state_dir is None else a.state_dir.resolve(strict=True)
    assert a.state_dir is None or state_dir.is_dir(),"durable directory must already exist"
    work.mkdir(parents=True,exist_ok=True)
    from sd15_state_location import locked_job
    with locked_job(work,state_dir):
        previous=load_state(state_dir/"trajectory.json",identity)
        if a.resume_only:
            assert previous is not None,"no committed trajectory; refusing to restart"
        cuts=None
        if a.segment_mac_limit is not None:
            cuts=AdaptiveCuts(exe,ROOT,a.latent_side,a.segment_stages,a.segment_mac_limit,a.snapshot_values_limit,a.timeout)
            # Refuse impossible plans before CLIP or U-Net inference. Future
            # predictions need a full path; an active partial path must fit too.
            if previous is None:
                cuts.plan(len(a.ids),0)
                if a.guidance!=1: cuts.plan(len(a.negative_ids),0)
            elif previous["step"]<a.steps:
                # Full paths for future steps only; allow a tighter budget
                # on the final partial prediction if its suffix fits.
                if previous["step"]+1<a.steps:
                    cuts.plan(len(a.ids),0)
                    if a.guidance!=1: cuts.plan(len(a.negative_ids),0)
                current=previous["unet"]; start=current[0] if current is not None else 0
                if a.guidance!=1 and previous["negative_epsilon"] is None:
                    cuts.plan(len(a.negative_ids),start)
                    cuts.plan(len(a.ids),0)
                else:
                    cuts.plan(len(a.ids),start)
        del previous
        with tempfile.TemporaryDirectory(prefix="nex-sd15-creator-") as tmp:
            d=pathlib.Path(tmp)
            for path,name in ((clip,"clip-sd15.safetensors"),(unet,"sd15-unet.safetensors"),(decoder,"taesd_decoder.safetensors")):
                (d/name).symlink_to(path)
            job=dict(seed=a.seed,positive_ids=a.ids,latent_side=a.latent_side,guidance=a.guidance,negative_ids=a.negative_ids)
            if a.guidance_rescale: job["guidance_rescale"]=a.guidance_rescale
            (d/"job.json").write_bytes(canonical(job))
            prefix=[str(exe),"run",str(ROOT/"tests/image_external/sd15_creator_resume.nex")]
            count=a.latent_side*a.latent_side*4
            if a.guidance==1:
                state=drive(prefix,d,work,identity,a.steps,count,len(a.ids)*768,a.segment_stages,a.timeout,a.max_segments,state_dir=state_dir,cuts=cuts)
            else:
                state=drive_guided(prefix,d,work,identity,a.steps,count,len(a.ids)*768,len(a.negative_ids)*768,a.segment_stages,a.timeout,a.max_segments,state_dir=state_dir,cuts=cuts)
            if state["step"]!=a.steps:
                partial=dict(status="partial",completed_steps=state["step"],completed_stages=state["unet"][0] if state["unet"] else 0)
                if a.guidance!=1: partial["branch"]="negative" if state["negative_epsilon"] is None else "positive"
                print(json.dumps(partial),flush=True); return
            assert state["unet"] is None
            if (work/"render-report.json").exists():
                report=json.loads((work/"render-report.json").read_bytes())
                assert report["identity"]==identity and report["state_sha256"]==hash_state(state)
                assert report["image_sha256"]==digest(work/"sd15.png")
                print(json.dumps(report,indent=2),flush=True); return
            (d/"latent.json").write_bytes(canonical(state["latent"]))
            out,log=command(prefix,[3],d,work,a.timeout,"decode")
            assert out.strip()=="PASS SD15 staged decode"
            img=(d/"sd15.png").read_bytes()
            assert img[:8]==b"\x89PNG\r\n\x1a\n" and img[12:16]==b"IHDR" and struct.unpack(">II",img[16:24])==(a.latent_side*8,a.latent_side*8)
            # Atomic output publication. Never call this numerical parity.
            fd,name=tempfile.mkstemp(dir=work,prefix=".image-")
            try:
                with os.fdopen(fd,"wb") as f: f.write(img); f.flush(); os.fsync(f.fileno())
                os.replace(name,work/"sd15.png")
            finally:
                if os.path.exists(name): os.unlink(name)
            report=dict(status="rendered_unverified",identity=identity,completed_steps=a.steps,
                        image_sha256=digest(work/"sd15.png"),latent_sha256=hash_state(state["latent"]),state_sha256=hash_state(state),
                        decode_log=log,scope=f"actual {a.latent_side*8}x{a.latent_side*8} PNG; independent end-to-end parity and semantic quality not established")
            from sd15_state_location import atomic_bytes
            atomic_bytes(work/"render-report.json",canonical(report))
            print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__": main()
