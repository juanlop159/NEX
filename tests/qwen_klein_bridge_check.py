"""Synthetic end-to-end prepared token -> Qwen context -> Klein latent update."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

from qwen_context_check import fixture as qfixture,pack,near
from qwen_context_oracle import context
from modern_klein_velocity_check import fixture as kfixture,checkpoint,oracle
from modern_klein_schedule_check import schedule
from modern_flow_oracle import flat,rows

ROOT=Path(__file__).resolve().parents[1]
def fixture():
    q,qd,qw=qfixture()
    k,kw,img,_=kfixture()
    kg=list(k["geometry"]);kg[1]=3*q["geometry"][1]
    rng=random.Random(2711)
    kw["txt_in.weight"]=[rng.randint(-7,7)/64 for _ in range(kg[1]*kg[2]*kg[3])]
    k=dict(k,geometry=kg,opts=[3,5,3,3,4,0],
           ids=flat([[0,0,0,i] for i in range(5)])+k["ids"][-12:],
           steps=2,step=0,image=rows(img,3*kg[0]))
    return dict(schema="nex-qwen-klein-step/1",qwen=q,klein=k),qd,qw,kw,img

def reference(job,qw,kw,img):
    q,k=job["qwen"],job["klein"];ts=schedule(k["opts"][0],k["steps"]);i=k["step"]
    v=oracle(dict(k,time=ts[i]),kw,img,flat(context(q,qw)))
    d=k["geometry"][0]
    return rows([x+(ts[i+1]-ts[i])*y for x,y in zip(img,v)],d)

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser();p.add_argument("nex",type=Path,nargs="?");p.add_argument("--vision",action="store_true")
    p.add_argument("--route",choices=("run","interpret"));a=p.parse_args()
    j,qd,qw,kw,img=fixture();want=reference(j,qw,kw,img);d=j["klein"]["geometry"][0]
    other=dict(j,qwen=dict(j["qwen"],ids=[2,4,8,0,0]))
    changed=reference(other,qw,kw,img)
    assert near(want,changed,100)>1e-9
    if not a.nex:
        print("PASS independent composed oracle prompt sensitivity; NEX not exercised");return
    exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp);names=list(qd)
        pack(work/"qwen-0.safetensors",names[::2],qd,qw)
        pack(work/"qwen-1.safetensors",names[1::2],qd,qw)
        (work/"klein-transformer.safetensors").write_bytes(checkpoint(kw,j["klein"]["geometry"]))
        frozen={p.name:p.read_bytes() for p in work.glob("*.safetensors")}
        def call(route,obj,backend,ok=True):
            (work/"qwen-klein.json").write_text(json.dumps(obj,allow_nan=False))
            q=subprocess.run([str(exe),route,str(ROOT/"tools/creator_qwen_klein_step.nex"),"0",str(backend)],
                             cwd=work,capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
            if not ok:assert q.returncode!=0;return
            assert q.returncode==0,q.stderr
            lines=q.stdout.decode().strip().splitlines()
            assert lines[0]=="NEX-QWEN-KLEIN-STEP/1" and lines[-1]=="END NEX-QWEN-KLEIN-STEP/1"
            data=[]
            for r in lines[1:-1]:
                assert r.startswith("[") and r.endswith("]")
                data.extend(float(v) for v in r[1:-1].replace(","," ").split())
            assert len(data)==len(img);return rows(data,d)
        for route in ((a.route,) if a.route else ("run","interpret")):
            error=0.
            for backend in ((0,1) if a.vision else (0,)):
                error=max(error,near(call(route,j,backend),want))
                error=max(error,near(call(route,other,backend),changed))
                retiled=dict(j,qwen=dict(j["qwen"],opts=[3,5,3,0]))
                error=max(error,near(call(route,retiled,backend),want))
                bad=dict(j,klein=dict(j["klein"],opts=[3,4,3,3,4,0]))
                call(route,bad,backend,False)
            print(route,"composed context and Euler maximum absolute error",error,flush=True)
        assert all((work/k).read_bytes()==v for k,v in frozen.items())
    print("PASS prepared-token to latent trajectory, prompt sensitivity, retiling and refusal")
if __name__=="__main__":main()
