"""Prepared-token -> context -> two flow steps -> full VAE -> PNG, synthetic only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from qwen_context_check import pack
from qwen_klein_bridge_check import fixture as bridge_fixture,reference
from modern_klein_velocity_check import checkpoint as klein_checkpoint
from flux2_vae_check import fixture as vae_fixture,checkpoint as vae_checkpoint,near,png_pixels,parse_rgb
from flux2_vae_oracle import decode,rgb8,flat

ROOT=Path(__file__).resolve().parents[1]
def fixture(*,wide=False):
    j,qd,qw,kw,img=bridge_fixture()
    stages=(16,16,16,4) if wide else (4,4,2,2)
    v,vw,_=vae_fixture(z=1,ph=1,pw=3,stages=stages)
    j=dict(j,schema="nex-qwen-klein-image/1",
           vae=dict(geometry=v["geometry"],patch_height=1,patch_width=3,opts=[13,3]))
    return j,qd,qw,kw,vw,img

def oracle(j,qw,kw,vw,img):
    x=img[:];k=j["klein"]
    for i in range(k["steps"]):
        x=flat(reference(dict(j,klein=dict(k,step=i)),qw,kw,x))
    v=j["vae"]
    return decode(x,v["patch_height"],v["patch_width"],v["geometry"],vw)

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser();p.add_argument("nex",type=Path,nargs="?")
    p.add_argument("--cpu-gemm",action="store_true",help="also exercise standard-runtime backend 2")
    p.add_argument("--wide",action="store_true",help="use 16 channels through all three expansion convolutions")
    p.add_argument("--vision",action="store_true");p.add_argument("--route",choices=("run","interpret"));a=p.parse_args()
    j,qd,qw,kw,vw,img=fixture(wide=a.wide);want=oracle(j,qw,kw,vw,img)
    changed=dict(j,qwen=dict(j["qwen"],ids=[2,4,8,0,0]))
    other=oracle(changed,qw,kw,vw,img)
    assert near(want,other,100)>1e-10
    changed_bytes=sum(x!=y for x,y in zip(rgb8(want),rgb8(other)))
    assert changed_bytes>0
    if not a.nex:
        print("PASS prepared-token-to-RGB oracle; NEX not exercised");return
    exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp);names=list(qd)
        pack(work/"qwen-0.safetensors",names[::2],qd,qw)
        pack(work/"qwen-1.safetensors",names[1::2],qd,qw)
        (work/"klein-transformer.safetensors").write_bytes(klein_checkpoint(kw,j["klein"]["geometry"]))
        vae_checkpoint(work/"flux2-decoder.safetensors",j["vae"]["geometry"],vw)
        frozen={p.name:p.read_bytes() for p in work.glob("*.safetensors")}
        image=work/"flux2.png"
        def call(route,obj,backend,ok=True):
            if image.exists():image.unlink()
            (work/"qwen-klein-image.json").write_text(json.dumps(obj,allow_nan=False))
            q=subprocess.run([str(exe),route,str(ROOT/"tools/creator_qwen_klein_image.nex"),"0",str(backend)],
                cwd=work,capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
            if not ok:assert q.returncode!=0 and not image.exists();return
            y=parse_rgb(q,"NEX-QWEN-KLEIN-IMAGE/1")
            assert png_pixels(image,48,16)==rgb8(y)
            return y
        backends=[0]+([1] if a.vision else [])+([2] if a.cpu_gemm else [])
        for route in ((a.route,) if a.route else ("run","interpret")):
            for backend in backends:
                err=0.
                retiled=dict(j,vae=dict(j["vae"],opts=[7,4]),qwen=dict(j["qwen"],opts=[3,5,3,0]))
                for obj,expected in ((j,want),(changed,other),(retiled,want)):
                    y=call(route,obj,backend)
                    err=max(err,near(y,expected))
                    assert rgb8(y)==rgb8(expected)
                bad=dict(j,vae=dict(j["vae"],patch_width=2))
                call(route,bad,backend,False)
                print(route,"backend",backend,"prepared-token to RGB max absolute error",err,
                      "changed RGB8 components",changed_bytes,flush=True)
            call(route,j,3,False)
        assert all((work/name).read_bytes()==raw for name,raw in frozen.items())
    print("PASS composed synthetic image generation and verified PNG; no real-weight quality claim")
if __name__=="__main__":main()
