"""Synthetic sharded Qwen3 context tests. No publisher assets or network needed."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

from qwen_context_oracle import context
ROOT=Path(__file__).resolve().parents[1]

def shapes(g,taps):
    vocab,d,q,k,hd,h,depth=g
    fields={"model.embed_tokens.weight":[vocab,d]}
    for i in range(taps[-1]):
        p=f"model.layers.{i}."
        for name,shape in (
            ("input_layernorm",[d]),("self_attn.q_proj",[q*hd,d]),
            ("self_attn.k_proj",[k*hd,d]),("self_attn.v_proj",[k*hd,d]),
            ("self_attn.q_norm",[hd]),("self_attn.k_norm",[hd]),
            ("self_attn.o_proj",[d,q*hd]),("post_attention_layernorm",[d]),
            ("mlp.gate_proj",[h,d]),("mlp.up_proj",[h,d]),("mlp.down_proj",[d,h])):
            fields[p+name+".weight"]=shape
    return fields

def fixture():
    rng=random.Random(2197);g=[17,6,4,2,4,9,4];taps=[1,2,3]
    dims=shapes(g,taps);weights={}
    for name,shape in dims.items():
        gain=name.endswith("norm.weight")
        weights[name]=[(1 if gain else 0)+rng.randint(-12,12)/64 for _ in range(math.prod(shape))]
    job=dict(schema="nex-qwen-context/1",geometry=g,taps=taps,opts=[2,3,4,0],
             ids=[1,4,8,0,0],positions=[0,1,2,3,4],valid=3)
    return job,dims,weights

def pack(path,fields,dims,weights,dtype="BF16"):
    header={};payload=bytearray()
    for name in fields:
        start=len(payload)
        for v in weights[name]:
            bits=struct.unpack("<I",struct.pack("<f",v))[0]
            assert bits&65535==0
            payload.extend(struct.pack("<H",bits>>16))
        header[name]=dict(dtype=dtype,shape=dims[name],data_offsets=[start,len(payload)])
    raw=json.dumps(header,separators=(",",":")).encode();raw+=b" "*(-len(raw)%8)
    path.write_bytes(struct.pack("<Q",len(raw))+raw+payload)

def near(a,b,tol=1e-10):
    assert len(a)==len(b)
    error=0.
    for x,y in zip(a,b):
        assert len(x)==len(y)
        for v,w in zip(x,y):
            assert math.isfinite(v) and math.isfinite(w)
            error=max(error,abs(v-w))
    assert error<=tol,error
    return error

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser();p.add_argument("nex",type=Path,nargs="?")
    p.add_argument("--vision",action="store_true");p.add_argument("--route",choices=("run","interpret"));a=p.parse_args()
    job,dims,w=fixture();want=context(job,w)
    assert len(want)==5 and all(len(row)==18 for row in want)
    future=dict(job,ids=[1,4,8,9,13])
    near(context(future,w)[:3],want[:3],0)
    assert near(context(dict(job,ids=[2,4,8,0,0]),w),want,100)>1e-6
    assert len(shapes([151936,2560,32,8,128,9728,36],[9,18,27]))==298
    if not a.nex:
        print("PASS independent oracle and expected descriptor census; NEX not exercised");return
    exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp);f0=work/"qwen-0.safetensors";f1=work/"qwen-1.safetensors"
        names=list(dims);group0=names[::2];group1=names[1::2]
        pack(f0,group0,dims,w);pack(f1,group1,dims,w);raw0=f0.read_bytes();raw1=f1.read_bytes()
        def call(route,obj,backend,ok=True):
            (work/"qwen-context.json").write_text(json.dumps(obj,allow_nan=False))
            q=subprocess.run([str(exe),route,str(ROOT/"tools/creator_qwen_context.nex"),"0",str(backend)],
                             cwd=work,capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
            if not ok:assert q.returncode!=0;return
            assert q.returncode==0,q.stderr
            lines=q.stdout.decode().strip().splitlines()
            assert lines[0]=="NEX-QWEN-CONTEXT/1" and lines[-1]=="END NEX-QWEN-CONTEXT/1"
            tile=obj["opts"][0];width=obj["geometry"][1]*3;rows=[]
            for i,line in enumerate(lines[1:-1]):
                assert line.startswith("[") and line.endswith("]")
                vals=[float(v) for v in line[1:-1].replace(","," ").split()]
                assert len(vals)==min(tile,len(obj["ids"])-i*tile)*width
                rows.extend(vals[k:k+width] for k in range(0,len(vals),width))
            return rows
        for route in ((a.route,) if a.route else ("run","interpret")):
            error=0.
            for backend in ((0,1) if a.vision else (0,)):
                for opts in ([1,3,4,0],[2,5,3,0],[5,7,9,0]):
                    obj=dict(job,opts=opts);error=max(error,near(call(route,obj,backend),want))
                near(call(route,future,backend)[:3],want[:3])
                changed=dict(job,ids=[2,4,8,0,0]);near(call(route,changed,backend),context(changed,w))
                for bad in (dict(job,valid=0),dict(job,taps=[1,2,4]),dict(job,ids=[17,4,8,0,0])):
                    call(route,bad,backend,False)
                pack(f1,group1+[group0[0]],dims,w);call(route,job,backend,False);f1.write_bytes(raw1)
                pack(f0,group0[1:],dims,w);call(route,job,backend,False);f0.write_bytes(raw0)
                pack(f0,group0,dims,w,dtype="F16");call(route,job,backend,False);f0.write_bytes(raw0)
            print(route,"sharded Qwen context maximum absolute error",error,flush=True)
        assert f0.read_bytes()==raw0 and f1.read_bytes()==raw1
    print("PASS sharded BF16 synthetic context, grouped causal attention, taps, partition and descriptor controls")
if __name__=="__main__":main()
