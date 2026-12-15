"""Exact feature-major conversion, negative controls, optional NEX parity."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import pack_feature_major as pack
from modern_flow_tiled_single_check import fixture,checkpoint,dense
from modern_flow_check import near
from modern_flow_oracle import rows,flat

def refused(fn,*args):
    try:fn(*args)
    except (OSError,ValueError,TypeError,KeyError):return
    raise AssertionError("expected refusal")

def make(path,dtype,o,i,values):
    w=pack.WIDTH[dtype]
    data=b"".join(v.to_bytes(w,"little") for v in values)
    raw=json.dumps({"test.weight":dict(dtype=dtype,shape=[o,i],data_offsets=[0,len(data)])},separators=(",",":")).encode()
    raw+=b" "*(-len(raw)%8)
    path.write_bytes(struct.pack("<Q",len(raw))+raw+data)

def pack_tests(root):
    for dtype,vals in (("F16",[0,0x8000,1,0x8001,0x3c00,0x7bff]),
                       ("BF16",[0,0x8000,1,0x8001,0x3f80,0x7f7f]),
                       ("F32",[0,0x80000000,1,0x80000001,0x3f800000,0x7f7fffff])):
        src=root/(dtype+".st");dst=root/(dtype+".io")
        o,i=3,5;bits=(vals*3)[:o*i]
        make(src,dtype,o,i,bits)
        result=pack.run("pack",src,dst,["test.weight"])
        assert result==pack.run("verify",src,dst,["test.weight"])
        with dst.open("rb") as f:
            d,shape,at=pack.index(f)["test.weight"]
            w=pack.WIDTH[d];raw=pack.exact(f,at,o*i*w)
            assert d==dtype and shape==[i,o]
            actual=[int.from_bytes(raw[j:j+w],"little") for j in range(0,len(raw),w)]
            assert actual==[bits[r*i+c] for c in range(i) for r in range(o)]
        refused(pack.run,"pack",src,dst,["test.weight"])
        old=dst.read_bytes();dst.write_bytes(old[:-1]+bytes([old[-1]^1]))
        refused(pack.run,"verify",src,dst,["test.weight"]);dst.write_bytes(old)
        refused(pack.run,"verify",src,dst,["missing"])
        refused(pack.run,"verify",src,src,["test.weight"])
        bits[-1]={"F16":0x7c00,"BF16":0x7f80,"F32":0x7f800000}[dtype]
        make(src,dtype,o,i,bits)
        bad=root/(dtype+".bad")
        refused(pack.run,"pack",src,bad,["test.weight"]);assert not bad.exists()
    # Exercise ragged raw slabs beyond the normal one-MiB boundary.
    src=root/"large.st";dst=root/"large.io";o,i=511,1027
    bits=[(r*13+c*7)%0x7c00 for r in range(o) for c in range(i)]
    make(src,"F16",o,i,bits)
    pack.run("pack",src,dst,["test.weight"])
    with dst.open("rb") as f:
        _,_,at=pack.index(f)["test.weight"]
        for r,c in ((0,0),(510,1026),(5,1025),(2,1024)):
            assert int.from_bytes(pack.exact(f,at+(c*o+r)*2,2),"little")==bits[r*i+c]

def runtime(root,exe,vision):
    j,p,x=fixture();n,heads,hd,h,*_=j["cfg"];d=heads*hd
    src=root/"modern-tiled.safetensors";dst=root/"modern-io.safetensors"
    raw,_,_=checkpoint(j,p);src.write_bytes(raw)
    pack.run("pack",src,dst,["linear2.weight"])
    want=dense(j,p,x)
    for route in ("run","interpret"):
        for backend in ((0,1) if vision else (0,)):
            for tile,panel,ff in ((3,7,4),(7,16,13)):
                obj=dict(j,cfg=[n,heads,hd,h,tile,panel,ff,0],tiles=rows(x,tile*d))
                (root/"modern-tiled.json").write_text(json.dumps(obj,allow_nan=False))
                def call(entry):
                    q=subprocess.run([str(exe),route,str(ROOT/"tools"/entry),str(backend)],cwd=root,
                                     capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
                    assert q.returncode==0,q.stderr
                    lines=q.stdout.decode().strip().splitlines()
                    assert lines[0]=="NEX-MODERN-TILED/1" and lines[-1]=="END NEX-MODERN-TILED/1"
                    return flat([[float(v) for v in line[1:-1].replace(","," ").split()] for line in lines[1:-1]])
                baseline=call("creator_modern_tiled_single.nex")
                packed=call("creator_modern_packed_single.nex")
                near(packed,want);near(packed,baseline,0)
        print(route,"packed and OI same output exactly",flush=True)
    assert src.read_bytes()==raw
    pack.run("verify",src,dst,["linear2.weight"])

def main():
    if not __debug__:raise SystemExit("assertions required")
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=Path,nargs="?")
    ap.add_argument("--vision",action="store_true");a=ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);pack_tests(root)
        if a.nex:runtime(root,a.nex.resolve(strict=True),a.vision)
    print("PASS exact sidecar bytes, refusals, ragged slabs"+(" and NEX single-block parity" if a.nex else "; NEX not exercised"))
if __name__=="__main__":main()
