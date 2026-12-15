"""Select the FLUX.2 VAE decoder tensors without changing their raw bits."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile

from pack_feature_major import digest,exact,finite,need,stamp,unique

PUBLISHER="black-forest-labs/FLUX.2-klein-4B"
SOURCE="vae/diffusion_pytorch_model.safetensors"
SHA256="ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04"
SIZE=168120878
GEOMETRY=(32,32,512,512,256,128,3)
WIDTH={"F32":4,"BF16":2,"F16":2}
CAP=65536
CHUNK=1024*1024
NAME=re.compile(r"[A-Za-z0-9_.-]{1,256}\Z")

def profile(g=GEOMETRY):
    z,groups,*rest=g;stages=rest[:4];blocks=rest[4]
    need(1<=z<=32 and 1<=groups<=32 and len(rest)==5 and 1<=blocks<=3 and
         all(1<=c<=512 and c%groups==0 for c in stages),"invalid decoder geometry")
    out={"bn.running_mean":[4*z],"bn.running_var":[4*z]}
    def conv(name,ci,co,k,rank=4):
        out[name+".weight"]=[co,ci] if rank==2 else [co,ci,k,k]
        out[name+".bias"]=[co]
    def norm(name,c):
        out[name+".weight"]=[c];out[name+".bias"]=[c]
    def res(name,ci,co):
        norm(name+".norm1",ci);conv(name+".conv1",ci,co,3)
        norm(name+".norm2",co);conv(name+".conv2",co,co,3)
        if ci!=co:conv(name+".conv_shortcut",ci,co,1)
    ci=stages[0];conv("post_quant_conv",z,z,1);conv("decoder.conv_in",z,ci,3)
    res("decoder.mid_block.resnets.0",ci,ci)
    name="decoder.mid_block.attentions.0";norm(name+".group_norm",ci)
    for proj in ("to_q","to_k","to_v","to_out.0"):conv(name+"."+proj,ci,ci,1,2)
    res("decoder.mid_block.resnets.1",ci,ci)
    for i,co in enumerate(stages):
        root=f"decoder.up_blocks.{i}."
        for j in range(blocks):res(root+f"resnets.{j}",ci,co);ci=co
        if i<3:conv(root+"upsamplers.0.conv",ci,ci,3)
    norm("decoder.conv_norm_out",ci);conv("decoder.conv_out",ci,3,3)
    return out

def source_index(f):
    size=stamp(f)[2];n=struct.unpack("<Q",exact(f,0,8))[0]
    need(2<=n<=CAP and 8+n<=size,"invalid source header length")
    raw=exact(f,8,n)
    need(raw.startswith(b"{"),"invalid source header")
    table=json.loads(raw.decode("ascii"),object_pairs_hook=unique)
    need(type(table) is dict and 0<len(table)<=1024,"invalid descriptor table")
    entries={};ranges=[]
    for name,e in table.items():
        if name=="__metadata__":
            need(type(e) is dict and all(type(k) is str and type(v) is str for k,v in e.items()),"invalid metadata")
            continue
        need(NAME.fullmatch(name) and type(e) is dict and set(e)=={"dtype","shape","data_offsets"},"invalid descriptor")
        dtype=e["dtype"];shape=e["shape"];offset=e["data_offsets"]
        need(type(dtype) is str and type(shape) is list and len(shape)<=8 and
             all(type(x) is int and x>0 for x in shape),"invalid dtype/shape")
        if dtype=="I64":
            need(name=="bn.num_batches_tracked" and shape==[],"unsupported integer tensor")
            width=8
        else:
            need(dtype in WIDTH,"unsupported dtype");width=WIDTH[dtype]
        need(type(offset) is list and len(offset)==2 and all(type(x) is int for x in offset),"invalid offsets")
        a,b=offset
        need(0<=a<b<=size-8-n and b-a==math.prod(shape)*width,"invalid extent")
        ranges.append((a,b));entries[name]=(dtype,shape,a+8+n,b-a)
    pos=0
    for a,b in sorted(ranges):
        need(a==pos,"gap or overlap");pos=b
    need(pos==size-8-n,"unclaimed bytes")
    return entries

def select(table,g=GEOMETRY):
    out={}
    for name,shape in profile(g).items():
        need(name in table,"missing tensor: "+name)
        dtype,actual,at,size=table[name]
        need(dtype in WIDTH and actual==shape,"descriptor differs: "+name)
        out[name]=(dtype,shape,at,size)
    return out

def header(entries):
    pos=0;fields={}
    for name,(dtype,shape,at,size) in entries.items():
        fields[name]=dict(dtype=dtype,shape=shape,data_offsets=[pos,pos+size]);pos+=size
    raw=json.dumps(fields,separators=(",",":"),ensure_ascii=True).encode("ascii")
    raw+=b" "*(-len(raw)%8)
    need(len(raw)<=CAP,"decoder header too large")
    return struct.pack("<Q",len(raw))+raw

def copy(src,dst,entries):
    dst.write(header(entries))
    for name,(dtype,shape,at,size) in entries.items():
        for offset in range(0,size,CHUNK):
            data=exact(src,at+offset,min(CHUNK,size-offset));finite(data,dtype)
            dst.write(data)

def verify(src,dst,entries):
    other=source_index(dst);need(set(other)==set(entries),"unexpected decoder tensor")
    for name,(dtype,shape,at,size) in entries.items():
        pd,ps,pa,pn=other[name]
        need((dtype,shape,size)==(pd,ps,pn),"decoder descriptor mismatch")
        for offset in range(0,size,CHUNK):
            n=min(CHUNK,size-offset);a=exact(src,at+offset,n);b=exact(dst,pa+offset,n)
            finite(a,dtype);need(a==b,"decoder bytes differ: "+name)

def census():
    p=profile()
    return dict(schema="nex-flux2-decoder-plan/1",publisher=PUBLISHER,source=SOURCE,
                source_sha256=SHA256,source_bytes=SIZE,tensors=len(p),
                parameters_and_stats=sum(math.prod(s) for s in p.values()),
                geometry=list(GEOMETRY),inference_executed=False)

def prepare(mode,source,dest):
    with source.open("rb") as src:
        before=stamp(src)
        need(before[2]==SIZE and digest(src)==SHA256,"publisher file identity mismatch")
        entries=select(source_index(src))
        def report(dst):
            other=stamp(dst);verify(src,dst,entries)
            result=dict(census(),schema="nex-flux2-decoder-proof/1",decoder_sha256=digest(dst),
                        decoder_bytes=other[2],verified=True)
            need(stamp(src)==before and stamp(dst)==other,"file changed during operation")
            return result
        if mode=="verify":
            with dest.open("rb") as dst:
                need(stamp(dst)[:2]!=before[:2],"source and decoder are the same file")
                return report(dst)
        need(mode=="extract" and not dest.exists() and not dest.is_symlink(),"destination exists or invalid mode")
        fd,tmp=tempfile.mkstemp(dir=dest.parent,prefix=".nex-decoder-")
        try:
            with os.fdopen(fd,"w+b") as dst:
                copy(src,dst,entries);dst.flush();os.fsync(dst.fileno());result=report(dst)
            os.link(tmp,dest);return result
        finally:os.unlink(tmp)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("plan","extract","verify"))
    p.add_argument("source",type=Path,nargs="?");p.add_argument("decoder",type=Path,nargs="?");a=p.parse_args()
    try:
        if a.mode=="plan":r=census()
        else:
            need(a.source is not None and a.decoder is not None,"explicit paths required")
            r=prepare(a.mode,a.source,a.decoder)
        print(json.dumps(r,sort_keys=True))
    except (OSError,ValueError,TypeError,KeyError,OverflowError,RecursionError,struct.error) as exc:p.exit(1,str(exc)+"\n")
if __name__=="__main__":main()
