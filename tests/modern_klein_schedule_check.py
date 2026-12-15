"""Test the schedule, full shape-only index and synthetic denoising with optional IO sidecars."""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from klein_checkpoint_audit import census,profile
from klein_packed_assets import groups
from pack_feature_major import run
from modern_klein_velocity_check import fixture,checkpoint,oracle
from modern_flow_oracle import flat,rows
from modern_flow_check import near

def schedule(n,k):
    a1,b1=8.73809524e-5,1.89833333;a2,b2=.00016927,.45666666
    y=a2*n+b2
    if n<=4300:
        slope=(y-(a1*n+b1))/190
        y=slope*k+(y-200*slope)
    return [1.]+[math.exp(y)/(math.exp(y)+1/(1-i/k)-1) for i in range(1,k)]+[0.]

def sparse(path,dtype="BF16"):
    pos=0;header={}
    for name,shape in profile().items():
        size=math.prod(shape)*2;header[name]=dict(dtype=dtype,shape=shape,data_offsets=[pos,pos+size]);pos+=size
    raw=json.dumps(header,separators=(",",":")).encode();raw+=b" "*(-len(raw)%8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q",len(raw))+raw)
        f.truncate(8+len(raw)+pos)
    return 8+len(raw)+pos

def main():
    if not __debug__:raise SystemExit("assertions required")
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=Path,nargs="?");ap.add_argument("--vision",action="store_true")
    ap.add_argument("--full-header",action="store_true");ap.add_argument("--route",choices=("run","interpret"));a=ap.parse_args()
    count=census()
    assert count["parameters"]==3875544576 and count["implied_header_and_prefix_bytes"]==16560
    gd,gs=groups();assert len(gd)==len(gs)==20 and len(set(gd+gs))==40
    assert all(k in profile() for k in gd+gs)
    if not a.nex:
        print("PASS geometry and sidecar group census; NEX not exercised");return
    exe=a.nex.resolve(strict=True);j,p,img,txt=fixture();v,c,*_=j["geometry"]
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp);asset=work/"klein-transformer.safetensors"
        def invoke(route,entry,args,ok=True):
            q=subprocess.run([str(exe),route,str(ROOT/"tools"/entry),*map(str,args)],
                cwd=work,capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
            if not ok:assert q.returncode!=0;return
            assert q.returncode==0,q.stderr
            return q.stdout.decode().strip().splitlines()
        def values(lines,marker):
            assert lines[0]==marker and lines[-1]=="END "+marker
            return flat([[float(x) for x in line[1:-1].replace(","," ").split()] for line in lines[1:-1]])
        for route in ((a.route,) if a.route else ("run","interpret")):
            for n,k in ((1,1),(1024,4),(4300,10),(4301,10),(16384,200)):
                r=invoke(route,"creator_klein_schedule.nex",[n,k])
                near(values(r,"NEX-KLEIN-SCHEDULE/1"),schedule(n,k))
            invoke(route,"creator_klein_schedule.nex",[0,4],False)
            invoke(route,"creator_klein_schedule.nex",[1024,0],False)
            if a.full_header:
                size=sparse(asset)
                r=invoke(route,"creator_klein_index.nex",[])
                assert values(r,"NEX-KLEIN-INDEX/1")==[149,5,20,size]
                asset.unlink()
                sparse(asset,"F16")
                invoke(route,"creator_klein_index.nex",[],False)
                asset.unlink()
        raw=checkpoint(p,j["geometry"]);asset.write_bytes(raw)
        for dest,names in zip(("klein-double-io.safetensors","klein-single-io.safetensors"),groups(j["geometry"])):
            run("pack",asset,work/dest,names)
        for route in ((a.route,) if a.route else ("run","interpret")):
            for backend in ((0,1) if a.vision else (0,)):
                x=img[:];want=img[:];ts=schedule(3,2)
                for step in range(2):
                    job=dict(j,schema="nex-klein-step/1",steps=2,step=step,image=rows(x,2*v))
                    (work/"klein-velocity.json").write_text(json.dumps(job,allow_nan=False))
                    original=invoke(route,"creator_klein_step.nex",[0,backend])
                    packed=invoke(route,"creator_klein_packed_step.nex",[0,backend])
                    assert original==packed
                    x=values(original,"NEX-KLEIN-STEP/1")
                    vel=oracle(dict(j,time=ts[step]),p,want,txt)
                    want=[a+(ts[step+1]-ts[step])*b for a,b in zip(want,vel)]
                    near(x,want)
                job["step"]=2;(work/"klein-velocity.json").write_text(json.dumps(job))
                invoke(route,"creator_klein_step.nex",[0,backend],False)
            print(route,"schedule and two-step packed/unpacked synthetic trajectory passed",flush=True)
        assert asset.read_bytes()==raw
    print("PASS no-reference flow trajectory; no pretrained inference or image quality claim")
if __name__=="__main__":main()
