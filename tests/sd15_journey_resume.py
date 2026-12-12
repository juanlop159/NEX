#!/usr/bin/env python3
"""Restartable real-weight U-Net diagnostic; all model operations run in NEX.
Only local trusted checkpoints. Hashes detect accidental changes, not attackers.
A completed segment is atomically committed; interruption loses only that segment."""
import argparse,hashlib,json,math,os,pathlib,subprocess,sys,tempfile,time
from taesd_check import ROOT,measured
from sd15_spatial_check import digest,SHA,REV

LIMIT=16*1024*1024
def canonical(value):
    return json.dumps(value,separators=(",",":"),sort_keys=True,allow_nan=False).encode("ascii")
def hash_state(state):
    return hashlib.sha256(canonical(state)).hexdigest()
def decode_snapshot(text):
    assert len(text)<=LIMIT,"snapshot stdout exceeds cap"
    lines=iter(text.splitlines())
    header=next(lines); assert header in ("NEX-SD-STATE/1","NEX-SD-STATE/2")
    def number():
        v=float(next(lines)); assert math.isfinite(v) and abs(v)<=1e100; return v
    def integer(lo,hi):
        v=number(); assert lo<=v<=hi and v==int(v); return int(v)
    def vector():
        return [number() for _ in range(integer(0,1048576))]
    done=integer(0,32); h=integer(1,64); c=integer(1,1280)
    x=vector(); t=vector(); count=integer(0,12); skips=[]
    for i in range(count):
        size=integer(-1,1048576)
        if size==-1:
            assert header=="NEX-SD-STATE/2" and 2<=done<=13 and i==count-1
            skips.append(x.copy())
        else:
            assert header!="NEX-SD-STATE/2" or i!=count-1,"missing alias marker"
            skips.append([number() for _ in range(size)])
    if header=="NEX-SD-STATE/2": assert 2<=done<=13 and count==done-1
    channels=vector(); trace=vector()
    assert len(x)==h*h*c and len(channels)==len(skips) and len(trace)==3*done
    assert next(lines)=="END "+header and next(lines,None) is None
    return [done,h,c,x,t,skips,channels,trace]

def save_state(path,identity,state):
    raw=canonical(dict(schema="nex-sd-resume/1",identity=identity,state=state,state_sha256=hash_state(state)))
    assert len(raw)<=LIMIT
    fd,name=tempfile.mkstemp(dir=path.parent,prefix=".resume-")
    try:
        with os.fdopen(fd,"wb") as f: f.write(raw); f.flush(); os.fsync(f.fileno())
        os.replace(name,path)
        # Persist rename on Linux/macOS; a local filesystem is required.
        fd=os.open(path.parent,os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
    finally:
        if os.path.exists(name): os.unlink(name)

def load_state(path,identity):
    if not path.exists(): return None
    assert path.stat().st_size<=LIMIT
    obj=json.loads(path.read_bytes())
    assert obj["schema"]=="nex-sd-resume/1" and obj["identity"]==identity,"snapshot belongs to a different job"
    assert hash_state(obj["state"])==obj["state_sha256"],"snapshot hash mismatch"
    return obj["state"]

def compact_stage_input(state):
    # Preserve canonical state and hash on disk. Only the ephemeral NEX
    # input loses the proven duplicate; v1 remains accepted everywhere.
    if not 2<=state[0]<=13 or not state[5]: return canonical(state)
    if canonical(state[3])!=canonical(state[5][-1]): return canonical(state)
    q=list(state); q[5]=[*state[5][:-1],[]]; q.append("last-skip-alias/1")
    return canonical(q)

def segment(prefix,cwd,target,state,logdir,timeout,compact=False):
    # Only the harness-owned temporary directory is modified.
    resume=cwd/"unet-state.json"
    if state is not None: resume.write_bytes(compact_stage_input(state) if compact else canonical(state))
    else: resume.unlink(missing_ok=True)
    start=state[0] if state is not None else 0
    assert start<target<=32
    fd,name=tempfile.mkstemp(dir=logdir,prefix=f"segment-{start:02d}-{target:02d}-",suffix=".log")
    log=pathlib.Path(name)
    before=time.monotonic()
    with os.fdopen(fd,"wb") as f:
        child=subprocess.Popen([*prefix,str(target),str(int(state is not None))],cwd=cwd,stdout=f,stderr=subprocess.STDOUT)
        try: rc=child.wait(timeout=timeout)
        except BaseException:
            child.kill(); child.wait(); raise
    assert rc==0,f"segment {start}->{target} failed: {log}"
    assert log.stat().st_size<=LIMIT
    result=decode_snapshot(log.read_text())
    assert result[0]==target
    return result,dict(start=start,target=target,seconds=time.monotonic()-before,log=log.name,log_sha256=digest(log),snapshot_wire_bytes=log.stat().st_size)

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights",type=pathlib.Path,required=True); ap.add_argument("--nex",type=pathlib.Path,required=True)
    ap.add_argument("--work",type=pathlib.Path,required=True,help="dedicated local diagnostic directory, same directory on resume")
    ap.add_argument("--case",type=int,choices=(0,1),default=0)
    ap.add_argument("--segment-stages",type=int,choices=range(1,9),default=1)
    ap.add_argument("--stop-after",type=int,choices=range(1,33),default=32)
    ap.add_argument("--timeout",type=int,default=1800)
    args=ap.parse_args(); weight=args.weights.resolve(); exe=args.nex.resolve(); work=args.work.resolve()
    assert args.timeout>0 and digest(weight)==SHA
    identity=dict(schema="nex-sd15-journey/1",source_commit=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                  binary_sha256=digest(exe),checkpoint_sha256=SHA,revision=REV,case=args.case,
                  latent_side=8,context_tokens=4,timestep=501)
    work.mkdir(parents=True,exist_ok=True)
    # Exclusive OS lock prevents two processes overwriting the same job.
    import fcntl
    with (work/"resume.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run_locked(args,weight,exe,work,identity)

def run_locked(args,weight,exe,work,identity):
    checkpoint=work/"resume.json"; state=load_state(checkpoint,identity)
    done=state[0] if state is not None else 0
    assert args.stop_after>=done
    with tempfile.TemporaryDirectory(prefix="nex-sd-resume-") as tmp:
        d=pathlib.Path(tmp); (d/"sd15-unet.safetensors").symlink_to(weight)
        prefix=[str(exe),"run",str(ROOT/"tests/image_external/sd15_journey.nex"),str(args.case)]
        while done<args.stop_after:
            target=min(done+args.segment_stages,args.stop_after)
            state,stats=segment(prefix,d,target,state,work,args.timeout)
            save_state(checkpoint,identity,state); done=target
            print(json.dumps(dict(status="segment_complete",**stats,state_sha256=hash_state(state))),flush=True)
        if done<32:
            print(json.dumps(dict(status="partial",completed_stages=done,state_sha256=hash_state(state))),flush=True); return
        ref,stats=measured([sys.executable,str(ROOT/"tests/sd15_unet_check.py"),"--weights",str(weight),"--reference",str(args.case)],d,args.timeout)
        want=json.loads(ref); got=state[7]+state[3]; assert len(got)==len(want)==352
        for i,(a,b) in enumerate(zip(got,want)):
            if i<96 and i%3==0: assert a==b,(i,a,b)
            else: assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8),(i,a,b)
        report=dict(schema="nex-sd15-resume-report/1",status="pass",identity=identity,
                    completed_stages=32,epsilon_values=256,state_sha256=hash_state(state),reference=stats,
                    max_abs_epsilon_error=max(abs(a-b) for a,b in zip(got[96:],want[96:])))
        with (work/"report.json").open("x") as f: json.dump(report,f,indent=2)
        print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__": main()
