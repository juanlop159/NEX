"""Decoder and extraction fixtures, exact source bytes, numerical and PNG oracle."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import zlib

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import flux2_vae_assets as assets
from flux2_vae_oracle import decode,rgb8,rows
from vision_io import check_image

def fixture(z=1,ph=1,pw=2,*,stages=(4,4,2,2)):
    rng=random.Random(3317);g=[z,1,*stages,1];p={}
    for name,shape in assets.profile(g).items():
        base=1 if name.endswith("norm1.weight") or name.endswith("norm2.weight") or name.endswith("group_norm.weight") or name.endswith("conv_norm_out.weight") or name=="bn.running_var" else 0
        p[name]=[base+rng.randint(-7,7)/32 for _ in range(math.prod(shape))]
    x=[rng.uniform(-1,1) for _ in range(ph*pw*4*z)]
    return dict(schema="nex-flux2-decode/1",geometry=g,patch_height=ph,patch_width=pw,opts=[1,7,3],
                latents=rows(x,4*z)),p,x

def checkpoint(path,g,p,extras=False):
    dims=assets.profile(g);header={};payload=bytearray()
    for name,values in p.items():
        first=len(payload)
        for v in values:
            bits=struct.unpack("<I",struct.pack("<f",v))[0];assert bits&65535==0
            payload.extend(struct.pack("<H",bits>>16))
        header[name]=dict(dtype="BF16",shape=dims[name],data_offsets=[first,len(payload)])
    if extras:
        for name,dtype,shape,data in (("bn.num_batches_tracked","I64",[],struct.pack("<q",4)),
                                     ("encoder.unused.weight","F32",[1],struct.pack("<f",1.5))):
            at=len(payload);payload.extend(data)
            header[name]=dict(dtype=dtype,shape=shape,data_offsets=[at,len(payload)])
    raw=json.dumps(header,separators=(",",":")).encode();raw+=b" "*(-len(raw)%8)
    path.write_bytes(struct.pack("<Q",len(raw))+raw+payload)

def refused(fn,*args):
    try:fn(*args)
    except (ValueError,TypeError,KeyError,OSError):return
    raise AssertionError("expected refusal")

def extraction(root,g,p):
    source=root/"source.safetensors";dest=root/"subset.safetensors"
    checkpoint(source,g,p,extras=True);original=source.read_bytes()
    with source.open("rb") as src:
        table=assets.source_index(src);entries=assets.select(table,g)
        assert set(table)-set(entries)=={"bn.num_batches_tracked","encoder.unused.weight"}
        with dest.open("w+b") as dst:
            assets.copy(src,dst,entries);dst.flush();assets.verify(src,dst,entries)
        with dest.open("rb") as dst:
            actual=assets.source_index(dst);assert set(actual)==set(entries)
            for name,(dtype,shape,at,n) in entries.items():
                _,_,pa,pn=actual[name]
                assert n==pn and assets.exact(src,at,n)==assets.exact(dst,pa,pn)
        bad=dict(table);bad.pop("bn.running_var");refused(assets.select,bad,g)
        bad=dict(table);bad["bn.running_var"]=("BF16",[1],0,2);refused(assets.select,bad,g)
        raw=dest.read_bytes();dest.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
        with dest.open("rb") as dst:refused(assets.verify,src,dst,entries)
        dest.write_bytes(raw)
    refused(assets.prepare,"extract",source,root/"not-original.safetensors")
    assert not (root/"not-original.safetensors").exists() and source.read_bytes()==original

def near(a,b,tol=1e-9):
    assert len(a)==len(b)
    assert all(math.isfinite(v) for v in a+b)
    err=max((abs(x-y) for x,y in zip(a,b)),default=0.)
    assert err<=tol,err
    return err

def paeth(a,b,c):
    p=a+b-c;ds=[abs(p-x) for x in (a,b,c)]
    return (a,b,c)[ds.index(min(ds))]
def png_pixels(path,w,h):
    data=path.read_bytes();check_image(data,dict(width=w,height=h))
    offset=8;compressed=bytearray()
    while offset<len(data):
        size,kind=struct.unpack_from(">I4s",data,offset)
        if kind==b"IDAT":compressed.extend(data[offset+8:offset+8+size])
        offset+=size+12
    raw=zlib.decompress(compressed);stride=3*w;prior=bytearray(stride);out=bytearray()
    for y in range(h):
        at=y*(stride+1);kind=raw[at];line=bytearray(raw[at+1:at+1+stride])
        for i in range(stride):
            a=line[i-3] if i>=3 else 0;b=prior[i];c=prior[i-3] if i>=3 else 0
            pred=(0,a,b,(a+b)//2,paeth(a,b,c))[kind]
            line[i]=(line[i]+pred)%256
        out.extend(line);prior=line
    return bytes(out)

def parse_rgb(q,marker):
    assert q.returncode==0,q.stderr
    ls=q.stdout.decode().strip().splitlines()
    assert ls[0]==marker and ls[-1]=="END "+marker
    return [float(v) for line in ls[1:-1] for v in line[1:-1].replace(","," ").split()]

def main():
    if not __debug__:raise SystemExit("assertions required")
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=Path,nargs="?");ap.add_argument("--vision",action="store_true")
    ap.add_argument("--cpu-gemm",action="store_true",help="also exercise standard-runtime backend 2")
    ap.add_argument("--route",choices=("run","interpret"));a=ap.parse_args()
    j,p,x=fixture();g=j["geometry"];ph,pw=j["patch_height"],j["patch_width"]
    want=decode(x,ph,pw,g,p);assert len(want)==16*ph*16*pw*3
    other=x[:];other[0]+=1
    assert near(decode(other,ph,pw,g,p),want,100)>1e-6
    census=assets.census();assert census["tensors"]==142 and census["parameters_and_stats"]==49620515
    print(json.dumps(census,sort_keys=True),flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp);extraction(work,g,p)
        if not a.nex:print("PASS extraction and reference-only checks; NEX not exercised");return
        exe=a.nex.resolve(strict=True);asset=work/"flux2-decoder.safetensors";checkpoint(asset,g,p)
        frozen=asset.read_bytes();image=work/"flux2.png"
        def invoke(route,obj,backend,ok=True,mode=0):
            if image.exists():image.unlink()
            (work/"flux2-decode.json").write_text(json.dumps(obj,allow_nan=False))
            q=subprocess.run([str(exe),route,str(ROOT/"tools/creator_flux2_decode.nex"),str(mode),str(backend)],
                cwd=work,capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
            if not ok:assert q.returncode!=0 and not image.exists();return
            y=parse_rgb(q,"NEX-FLUX2-DECODE/1")
            assert png_pixels(image,16*pw,16*ph)==rgb8(y)
            return y
        backends=[0]+([1] if a.vision else [])+([2] if a.cpu_gemm else [])
        for route in ((a.route,) if a.route else ("run","interpret")):
            for backend in backends:
                error=0.
                for itile,tile,panel in ((1,7,3),(2,16,4),(1,31,1)):
                    obj=dict(j,opts=[itile,tile,panel],latents=rows(x,itile*4*g[0]))
                    y=invoke(route,obj,backend);error=max(error,near(y,want))
                    assert rgb8(y)==rgb8(want)
                invoke(route,j,backend,False,mode=1)
                invoke(route,dict(j,opts=[1,0,3]),backend,False)
                damaged=dict(p);damaged["bn.running_var"]=[-1.]*len(p["bn.running_var"])
                checkpoint(asset,g,damaged);invoke(route,j,backend,False);asset.write_bytes(frozen)
                damaged=dict(p);damaged.pop("decoder.conv_out.bias")
                checkpoint(asset,g,damaged);invoke(route,j,backend,False);asset.write_bytes(frozen)
                print(route,"backend",backend,"decoder max absolute error",error,flush=True)
            invoke(route,j,3,False)
        assert asset.read_bytes()==frozen
    print("PASS full synthetic decoder, exact raster, global tile consistency and descriptor refusals")
if __name__=="__main__":main()
