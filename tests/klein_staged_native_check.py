"""Native binary64 round-trip and staged/monolithic image identity on small fixtures."""
import argparse
import io
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile

from klein_seeded_check import initial,coordinates
from qwen_klein_vae_check import fixture
from qwen_klein_bridge_check import reference
from qwen_context_oracle import context
from qwen_context_check import pack
from modern_klein_velocity_check import checkpoint as klein_checkpoint
from flux2_vae_check import checkpoint as vae_checkpoint,near,png_pixels
from flux2_vae_oracle import flat,decode,rgb8
from klein_stage_codec_check import VALUES
from klein_native_evidence import export

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from klein_stage_codec import HEADER,MAGIC,START,END,spec,stream_to_tensor,inspect_tensor

def read_values(path,shape):
    inspect_tensor(path,shape);raw=path.read_bytes()[HEADER.size:]
    return [v for (v,) in struct.iter_unpack("<d",raw)]

def run(exe,work,route,entry,*args):
    return subprocess.run([str(exe),route,str(ROOT/"tools"/entry),*map(str,args)],cwd=work,
                          capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)

def transport(exe,work,route):
    shape=(1,5,8,0);rng=random.Random(7319)
    vals=VALUES+[math.ldexp(rng.uniform(-1,1),rng.randint(-1050,310)) for _ in range(32)]
    original=HEADER.pack(MAGIC,*shape)+struct.pack("<"+"d"*len(vals),*vals)
    src=work/"stage-input.f64";src.write_bytes(original)
    for tile in (1,3,5):
        q=run(exe,work,route,"creator_klein_stage_io.nex",*shape,tile)
        assert q.returncode==0,q.stderr
        path=work/f"roundtrip-{tile}.f64";stream_to_tensor(io.BytesIO(q.stdout),path,shape)
        got=read_values(path,shape)
        # The runtime's numeric zero sign is not part of the API contract.
        for a,b in zip(vals,got):
            assert a==b,(a,b)
            if a!=0:assert struct.pack("<d",a)==struct.pack("<d",b)
        path.unlink()
    for raw in (original[:-1],b"WRONG!!!"+original[8:],
                HEADER.pack(MAGIC,2,5,8,1)+original[24:],
                original[:24]+struct.pack("<d",float("inf"))+original[32:],
                original[:24]+struct.pack("<d",1e101)+original[32:]):
        src.write_bytes(raw)
        assert run(exe,work,route,"creator_klein_stage_io.nex",*shape,3).returncode!=0
    src.unlink()

def pipeline(exe,work,route,backend,fast=False,prefix=False,projected=False,packed=False,evidence=None):
    j,qd,qw,kw,vw,_=fixture();k=j["klein"];q=j["qwen"];v=j["vae"]
    ph,pw,d=v["patch_height"],v["patch_width"],k["geometry"][0];nt=len(q["ids"])
    seed=17;img=initial(ph,pw,d,seed);ids=coordinates(nt,ph,pw)
    expected=dict(j,klein=dict(k,ids=ids))
    seeded=dict(schema="nex-klein-seeded/1",seed=seed,qwen={x:y for x,y in q.items() if x!="positions"},
                klein={x:y for x,y in k.items() if x not in ("image","ids","step","context","time")},vae=v)
    names=list(qd)
    pack(work/"qwen-0.safetensors",names[::2],qd,qw)
    pack(work/"qwen-1.safetensors",names[1::2],qd,qw)
    (work/"klein-transformer.safetensors").write_bytes(klein_checkpoint(kw,k["geometry"]))
    vae_checkpoint(work/"flux2-decoder.safetensors",v["geometry"],vw)
    if packed:
        from klein_packed_assets import groups
        from pack_feature_major import run as pack_weights
        original=work/"klein-transformer.safetensors"
        for name,names in zip(("klein-double-io.safetensors","klein-single-io.safetensors"),groups(k["geometry"])):
            assert pack_weights("pack",original,work/name,names)["verified"]
    frozen={p.name:p.read_bytes() for p in work.glob("*.safetensors")}
    (work/"klein-seeded.json").write_text(json.dumps(seeded))
    monolithic=run(exe,work,route,"creator_klein_seeded.nex",0,backend,0)
    assert monolithic.returncode==0,monolithic.stderr
    image=work/"flux2.png";want=image.read_bytes();image.unlink()
    def call(stage,ok=True):
        r=run(exe,work,route,"creator_klein_stage.nex",2*int(fast)+4*int(prefix)+8*int(projected)+16*int(packed),backend,stage)
        if not ok:assert r.returncode!=0 and not image.exists();return
        assert r.returncode==0,r.stderr
        return r
    call(1,False) # context cannot be skipped
    r=call(0);shape=spec(seeded,0,projected);ctx=work/("projected.f64" if projected else "context.f64")
    context_receipt=stream_to_tensor(io.BytesIO(r.stdout),ctx,shape)
    expected_context=context(q,qw)
    if projected:
        import math
        width=k["geometry"][2]*k["geometry"][3];ci=k["geometry"][1]
        weight=kw["txt_in.weight"]
        expected_context=[[math.fsum(v*weight[o*ci+i] for i,v in enumerate(row)) for o in range(width)] for row in expected_context]
        raw=ctx.read_bytes();ctx.write_bytes(HEADER.pack(MAGIC,1,*shape[1:])+raw[24:])
        call(1,False);ctx.write_bytes(raw)
    errors=[near(read_values(ctx,shape),flat(expected_context),1e-10)];latent_receipts=[]
    if packed:
        path=work/"klein-double-io.safetensors";held=work/"double.hold"
        path.rename(held)
        try:call(1,False)
        finally:held.rename(path)
    latent=work/"latent.f64";steps=k["steps"]
    for i in range(1,steps+1):
        if i==2:
            raw=latent.read_bytes()
            latent.write_bytes(HEADER.pack(MAGIC,2,ph*pw,d,2)+raw[24:])
            call(i,False);latent.write_bytes(raw)
        r=call(i);temp=work/f"latent-{i}.f64";shape=spec(seeded,i)
        latent_receipts.append(stream_to_tensor(io.BytesIO(r.stdout),temp,shape))
        img=flat(reference(dict(expected,klein=dict(expected["klein"],step=i-1)),qw,kw,img))
        errors.append(near(read_values(temp,shape),img,1e-10))
        os.replace(temp,latent)
    # Decoder stage must not reopen Qwen, Klein, or context.
    ctx.unlink()
    held=[]
    for name in frozen:
        if name!="flux2-decoder.safetensors":
            a=work/name;b=work/(name+".hold");a.rename(b);held.append((a,b))
    try:
        r=call(steps+1);assert r.stdout==START+END
        assert image.read_bytes()==want,"staged PNG differs from uninterrupted PNG"
        # Independent RGB oracle, not merely parity between two native routes.
        pixels=png_pixels(image,16*pw,16*ph)
        assert len(pixels)==16*ph*16*pw*3
        assert pixels==rgb8(decode(img,ph,pw,v["geometry"],vw)),"staged RGB8 differs from independent decoder"
    finally:
        for a,b in held:b.rename(a)
    assert all((work/name).read_bytes()==raw for name,raw in frozen.items())
    if evidence is not None:
        export(evidence,exe,route,backend,2*int(fast)+4*int(prefix)+8*int(projected)+16*int(packed),seeded,frozen,context_receipt,latent_receipts,image.read_bytes(),want,errors)
    print(route,backend,"PASS staged context/Euler/PNG identity and independent latent oracle",flush=True)

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser();p.add_argument("nex",type=Path)
    p.add_argument("--packed-weights",action="store_true");p.add_argument("--projected-context",action="store_true");p.add_argument("--vision",action="store_true");p.add_argument("--cpu-gemm",action="store_true",help="exercise standard-runtime backend 2");p.add_argument("--route",choices=("run","interpret"));
    p.add_argument("--evidence-dir",type=Path,help="new directory for completed synthetic diagnostic cases");a=p.parse_args()
    exe=a.nex.resolve(strict=True)
    if a.evidence_dir is not None:a.evidence_dir.mkdir(mode=0o700,parents=False,exist_ok=False)
    for route in ((a.route,) if a.route else ("run","interpret")):
        with tempfile.TemporaryDirectory() as tmp:transport(exe,Path(tmp),route)
        for backend in ((0,1,2) if a.vision and a.cpu_gemm else (0,1) if a.vision else (0,2) if a.cpu_gemm else (0,)):
            with tempfile.TemporaryDirectory() as tmp:pipeline(exe,Path(tmp),route,backend,fast=a.projected_context,prefix=a.projected_context,projected=a.projected_context,packed=a.packed_weights,evidence=a.evidence_dir)
if __name__=="__main__":main()
