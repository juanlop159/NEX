"""Native seeded preparation and composed tiny model image test."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from qwen_klein_vae_check import fixture,oracle
from qwen_context_check import pack
from modern_klein_velocity_check import checkpoint as klein_checkpoint
from flux2_vae_check import checkpoint as vae_checkpoint,near,png_pixels,parse_rgb
from flux2_vae_oracle import rgb8
ROOT=Path(__file__).resolve().parents[1]

def initial(ph,pw,d,seed):
    # Independent scalar reference for the explicitly named RNG.
    import random
    del random
    n=ph*pw;raw=[];s=seed
    for i in range((n*d+1)//2):
        s=s*16807%2147483647;u=s/2147483647
        s=s*16807%2147483647;v=s/2147483647
        r=math.sqrt(-2*math.log(u));a=2*math.pi*v
        raw.extend((r*math.cos(a),r*math.sin(a)))
    return [raw[j*n+i] for i in range(n) for j in range(d)]
def coordinates(nt,ph,pw):
    return [v for i in range(nt) for v in (0,0,0,i)]+[v for y in range(ph) for x in range(pw) for v in (0,y,x,0)]
def values(line):
    assert line.startswith("[") and line.endswith("]")
    return [float(v) for v in line[1:-1].replace(","," ").split()]

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser();p.add_argument("nex",type=Path,nargs="?")
    p.add_argument("--vision",action="store_true");p.add_argument("--cpu-gemm",action="store_true",help="exercise standard-runtime backend 2");p.add_argument("--route",choices=("run","interpret"));a=p.parse_args()
    j,qd,qw,kw,vw,_=fixture();k=j["klein"];q=j["qwen"];v=j["vae"]
    ph,pw,d=v["patch_height"],v["patch_width"],k["geometry"][0];nt=len(q["ids"])
    seed=17;img=initial(ph,pw,d,seed);ids=coordinates(nt,ph,pw)
    expected=dict(j,klein=dict(k,ids=ids))
    want=oracle(expected,qw,kw,vw,img)
    alternate=oracle(expected,qw,kw,vw,initial(ph,pw,d,73))
    assert near(want,alternate,100)>1e-8
    seeded=dict(schema="nex-klein-seeded/1",seed=seed,qwen={x:y for x,y in q.items() if x!="positions"},
                klein={x:y for x,y in k.items() if x not in ("image","ids","step","context","time")},vae=v)
    if not a.nex:print("PASS seeded coordinate/noise and composed oracle only");return
    exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp);names=list(qd)
        pack(work/"qwen-0.safetensors",names[::2],qd,qw);pack(work/"qwen-1.safetensors",names[1::2],qd,qw)
        (work/"klein-transformer.safetensors").write_bytes(klein_checkpoint(kw,k["geometry"]))
        vae_checkpoint(work/"flux2-decoder.safetensors",v["geometry"],vw)
        frozen={p.name:p.read_bytes() for p in work.glob("*.safetensors")}
        def run(route,entry,*args):
            return subprocess.run([str(exe),route,str(ROOT/"tools"/entry),*map(str,args)],cwd=work,
                capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
        for route in ((a.route,) if a.route else ("run","interpret")):
            for tile in (1,2,3):
                r=run(route,"creator_klein_inputs.nex",nt,ph,pw,d,tile,17)
                assert r.returncode==0,r.stderr
                ls=r.stdout.decode().strip().splitlines()
                assert ls[0]=="NEX-KLEIN-INPUTS/1" and ls[-1]=="END NEX-KLEIN-INPUTS/1"
                assert values(ls[1])==ids
                near([x for l in ls[2:-1] for x in values(l)],img,1e-12)
            assert run(route,"creator_klein_inputs.nex",nt,ph,pw,d,1,0).returncode!=0
            for backend in ((0,1,2) if a.vision and a.cpu_gemm else (0,1) if a.vision else (0,2) if a.cpu_gemm else (0,)):
                for s,y in ((17,want),(73,alternate)):
                    (work/"klein-seeded.json").write_text(json.dumps(dict(seeded,seed=s)))
                    r=run(route,"creator_klein_seeded.nex",0,backend,1)
                    actual=parse_rgb(r,"NEX-KLEIN-SEEDED/1");near(actual,y)
                    image=work/"flux2.png";assert png_pixels(image,16*pw,16*ph)==rgb8(actual)
                    before=image.read_bytes();image.unlink()
                    r=run(route,"creator_klein_seeded.nex",0,backend,0)
                    assert r.returncode==0 and r.stdout.splitlines()==[b"NEX-KLEIN-SEEDED/1",b"END NEX-KLEIN-SEEDED/1"]
                    assert image.read_bytes()==before;image.unlink()
                    # Cache must not alter complete decoded RGB or final PNG.
                    r=run(route,"creator_klein_seeded.nex",2,backend,1)
                    cached=parse_rgb(r,"NEX-KLEIN-SEEDED/1")
                    near(cached,y);assert cached==actual and image.read_bytes()==before
                    image.unlink()
                    r=run(route,"creator_klein_seeded.nex",2,backend,0)
                    assert r.returncode==0 and r.stdout.splitlines()==[b"NEX-KLEIN-SEEDED/1",b"END NEX-KLEIN-SEEDED/1"]
                    assert image.read_bytes()==before;image.unlink()
        assert all((work/name).read_bytes()==raw for name,raw in frozen.items())
    print("PASS native seeded preparation and complete tiny synthetic image route")
if __name__=="__main__":main()
