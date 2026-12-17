"""End-to-end safetensors packing: byte identity, multiple slabs, atomic refusal."""
import hashlib
import json
from pathlib import Path
import random
import statistics
import struct
import sys
import tempfile
import time
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import pack_feature_major as pack
from feature_major_bytes_check import old_finite,old_row


def refuse(fn,*args):
    try:fn(*args)
    except (ValueError,OSError):return
    raise AssertionError("expected refusal")


def make_source(path):
    rng=random.Random(8391);entries={};data=bytearray()
    # 3072*175*2 crosses the production 1 MiB slab boundary.
    for name,dtype,o,i in (("bf16","BF16",3072,175),("fp16","F16",13,19),("fp32","F32",17,23)):
        width=pack.WIDTH[dtype];fmt="<I" if width==4 else "<H"
        patterns={"BF16":[0,0x8000,1,0x8001,0x3f80,0xbf80,0x7f7f],"F16":[0,0x8000,1,0x8001,0x3c00,0xbc00,0x7bff],"F32":[0,0x80000000,1,0x80000001,0x3f800000,0xbf800000,0x7f7fffff]}[dtype]
        start=len(data)
        data.extend(b"".join(struct.pack(fmt,rng.choice(patterns)) for _ in range(o*i)))
        entries[name]=dict(dtype=dtype,shape=[o,i],data_offsets=[start,len(data)])
    head=json.dumps(entries,separators=(",",":")).encode();head+=b" "*(-len(head)%8)
    path.write_bytes(struct.pack("<Q",len(head))+head+data)
    return entries,bytes(data)


def main():
    if not __debug__:raise SystemExit("assertions required")
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);src=root/"source.safetensors";dst=root/"packed.safetensors";ref=root/"reference.safetensors"
        entries,raw=make_source(src);frozen=src.read_bytes();names=list(entries)
        start=time.perf_counter();result=pack.run("pack",src,dst,names);pack_seconds=time.perf_counter()-start
        assert result["verified"] is True and result["source_sha256"]==hashlib.sha256(frozen).hexdigest()
        packed=dst.read_bytes();assert result["sidecar_sha256"]==hashlib.sha256(packed).hexdigest()
        with dst.open("rb") as f:
            table=pack.index(f)
            for name,e in entries.items():
                o,i=e["shape"];width=pack.WIDTH[e["dtype"]];a,b=e["data_offsets"];source=raw[a:b]
                dtype,shape,offset=table[name];assert dtype==e["dtype"] and shape==[i,o]
                expected=b"".join(source[(j*i+k)*width:(j*i+k+1)*width] for k in range(i) for j in range(o))
                assert pack.exact(f,offset,len(expected))==expected
        with patch.object(pack,"finite_lanes",old_finite),patch.object(pack,"row_matches",old_row):
            assert pack.run("pack",src,ref,names)==result
        assert ref.read_bytes()==packed
        timings={"reference":[],"lanes":[]}
        for mode in ("reference","lanes","lanes","reference","reference","lanes"):
            start=time.perf_counter()
            if mode=="reference":
                with patch.object(pack,"finite_lanes",old_finite),patch.object(pack,"row_matches",old_row):assert pack.run("verify",src,dst,names)==result
            else:assert pack.run("verify",src,dst,names)==result
            timings[mode].append(time.perf_counter()-start)
        # Change data in both the first and the final slab, and at the last tensor.
        for at in (table["bf16"][2],table["bf16"][2]+1044480,table["fp32"][2]+17*23*4-1):
            bad=bytearray(packed);bad[at]^=1;dst.write_bytes(bad)
            refuse(pack.run,"verify",src,dst,names)
        dst.write_bytes(packed)
        refuse(pack.run,"pack",src,dst,names);refuse(pack.run,"verify",src,src,names)
        # Nonfinite source must not publish a destination, even after partial packing.
        bad=bytearray(frozen);bad[-4:]=struct.pack("<I",0x7f800000);src.write_bytes(bad)
        invalid=root/"invalid.safetensors";refuse(pack.run,"pack",src,invalid,names)
        assert not invalid.exists() and not list(root.glob(".nex-io-*"))
        src.write_bytes(frozen);assert pack.run("verify",src,dst,names)==result
        assert src.read_bytes()==frozen and dst.read_bytes()==packed
        print("PASS",len(raw),"payload bytes; all 3 dtypes, exact original/optimized sidecar identity, mutation and atomic refusal")
        print("Pack seconds",pack_seconds,"verify seconds",timings,"median ratio",statistics.median(timings["reference"])/statistics.median(timings["lanes"]))
if __name__=="__main__":main()
