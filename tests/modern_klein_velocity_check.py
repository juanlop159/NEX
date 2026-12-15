"""Synthetic publisher-named transformer, independent FP64 oracle and descriptor controls."""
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
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from klein_checkpoint_audit import profile,validate_table,census
from pack_feature_major import index
from modern_flow_oracle import linear,flat,rows,stack
from modern_flow_check import near

def fixture():
    # Small but structurally complete: 1 double, 1 single, all global weights.
    rng=random.Random(1907);g=[4,6,1,8,11,1,1]
    v,c,heads,hd,h,nd,ns=g;d=heads*hd
    params={}
    for name,shape in profile(g).items():
        params[name]=[rng.randint(-7,7)/64 for _ in range(math.prod(shape))]
        if name.endswith(".scale"):params[name]=[1+x for x in params[name]]
    img=[rng.uniform(-1,1) for _ in range(3*v)]
    txt=[rng.uniform(-1,1) for _ in range(2*c)]
    ids=[0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,1,0,0]
    return dict(schema="nex-klein-velocity/1",geometry=g,opts=[3,2,2,3,4,0],ids=ids,axes=[2,2,2,2],
                time=.37,image=rows(img,2*v),context=rows(txt,2*c)),params,img,txt

def checkpoint(p,g):
    shape=profile(g);table={};payload=bytearray()
    for name,vals in p.items():
        start=len(payload)
        for z in vals:
            bits=struct.unpack("<I",struct.pack("<f",z))[0];assert bits&65535==0
            payload.extend(struct.pack("<H",bits>>16))
        table[name]=dict(dtype="BF16",shape=shape[name],data_offsets=[start,len(payload)])
    raw=json.dumps(table,separators=(",",":")).encode();raw+=b" "*(-len(raw)%8)
    return struct.pack("<Q",len(raw))+raw+payload

def oracle(j,p,img,txt):
    v,c,heads,hd,h,nd,ns=j["geometry"];d=heads*hd
    shapes=profile(j["geometry"])
    def io(name):
        o,i=shapes[name];a=p[name]
        return [a[r*i+k] for k in range(i) for r in range(o)]
    def proj(x,name):
        return linear(x,io(name),shapes[name][0])
    def silu(a):return [x/(1+math.exp(-x)) for x in a]
    t=j["time"]*1000;angles=[t*10000**(-k/128) for k in range(128)]
    emb=[math.cos(x) for x in angles]+[math.sin(x) for x in angles]
    time=proj([silu(proj([emb],"time_in.in_layer.weight")[0])],"time_in.out_layer.weight")[0]
    mod=lambda name:proj([silu(time)],name)[0]
    def double(i,side):
        root=f"double_blocks.{i}.{side}_"
        return [io(root+"attn.qkv.weight"),p[root+"attn.norm.query_norm.scale"],
                p[root+"attn.norm.key_norm.scale"],io(root+"attn.proj.weight"),
                io(root+"mlp.0.weight"),io(root+"mlp.2.weight")]
    def single(i):
        root=f"single_blocks.{i}."
        return [io(root+"linear1.weight"),p[root+"norm.query_norm.scale"],
                p[root+"norm.key_norm.scale"],io(root+"linear2.weight")]
    return stack(dict(cfg=[heads,hd,h,v,1e-6,2000],axes=j["axes"],ids=j["ids"],
                      img=flat(proj(rows(img,v),"img_in.weight")),txt=flat(proj(rows(txt,c),"txt_in.weight")),
                      imod=mod("double_stream_modulation_img.lin.weight"),
                      tmod=mod("double_stream_modulation_txt.lin.weight"),
                      smod=mod("single_stream_modulation.lin.weight"),
                      lastmod=mod("final_layer.adaLN_modulation.1.weight"),
                      lastw=io("final_layer.linear.weight"),
                      double=[[double(i,"img"),double(i,"txt")] for i in range(nd)],
                      single=[single(i) for i in range(ns)]))

def main():
    if not __debug__:raise SystemExit("assertions required")
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=Path,nargs="?");ap.add_argument("--vision",action="store_true")
    ap.add_argument("--route",choices=("run","interpret"));a=ap.parse_args()
    j,p,img,txt=fixture();g=j["geometry"];v,c,*_=g
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp);asset=work/"klein-transformer.safetensors";raw=checkpoint(p,g);asset.write_bytes(raw)
        with asset.open("rb") as f:table=index(f)
        assert validate_table(table,g)==sum(len(x) for x in p.values())
        for bad in ({k:v for k,v in table.items() if k!="img_in.weight"},dict(table,extra=("BF16",[1],0)),
                    dict(table,**{"img_in.weight":("BF16",[v,8],0)})):
            try:validate_table(bad,g)
            except ValueError:pass
            else:raise AssertionError("expected descriptor rejection")
        count=census();assert count["tensors"]==149
        print(json.dumps(count,sort_keys=True),flush=True)
        if not a.nex:return
        exe=a.nex.resolve(strict=True)
        def invoke(route,obj,backend,ok=True,mode=0):
            (work/"klein-velocity.json").write_text(json.dumps(obj,allow_nan=False))
            q=subprocess.run([str(exe),route,str(ROOT/"tools/creator_klein_velocity.nex"),str(mode),str(backend)],
                             cwd=work,capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
            if not ok:assert q.returncode!=0;return
            assert q.returncode==0,q.stderr
            ls=q.stdout.decode().strip().splitlines();assert ls[0]=="NEX-KLEIN-VELOCITY/1" and ls[-1]=="END NEX-KLEIN-VELOCITY/1"
            return flat([[float(v) for v in r[1:-1].replace(","," ").split()] for r in ls[1:-1]])
        for route in ((a.route,) if a.route else ("run","interpret")):
            err=0.
            for backend in ((0,1) if a.vision else (0,)):
                for tile,panel,ff,t in ((2,3,4,.37),(3,7,5,.91)):
                    obj=dict(j,opts=[3,2,tile,panel,ff,0],image=rows(img,min(tile,3)*v),
                             context=rows(txt,min(tile,2)*c),time=t)
                    err=max(err,near(invoke(route,obj,backend),oracle(obj,p,img,txt)))
                invoke(route,j,backend,False,mode=1)
                invoke(route,dict(j,time=1.1),backend,False)
                invoke(route,dict(j,axes=[2,2,4,2]),backend,False)
                bad=dict(p);bad.pop("img_in.weight");asset.write_bytes(checkpoint(bad,g))
                invoke(route,j,backend,False);asset.write_bytes(raw)
            print(route,"publisher-name transformer FP64 oracle max error",err,flush=True)
        assert asset.read_bytes()==raw
    print("PASS synthetic publisher layout and complete no-reference transformer evaluation")
if __name__=="__main__":main()
