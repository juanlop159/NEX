#!/usr/bin/env python3
"""Validate the local original Klein 4B transformer without downloading or loading weights."""
import argparse
import json
import math
from pathlib import Path
from pack_feature_major import index,stamp,digest,need

PUBLISHER="black-forest-labs/FLUX.2-klein-4B"
FILENAME="flux-2-klein-4b.safetensors"
SHA256="ec3d4e733a771f61c052fb4856c48b336c55eaf2c65487c2a1faeb9bbda7a343"
PUBLISHED_BYTES=7751105712
GEOMETRY=(128,7680,24,128,9216,5,20)

def profile(g=GEOMETRY):
    v,c,heads,hd,h,nd,ns=g;d=heads*hd
    out={"img_in.weight":[d,v],"txt_in.weight":[d,c],
         "time_in.in_layer.weight":[d,256],"time_in.out_layer.weight":[d,d],
         "double_stream_modulation_img.lin.weight":[6*d,d],
         "double_stream_modulation_txt.lin.weight":[6*d,d],
         "single_stream_modulation.lin.weight":[3*d,d],
         "final_layer.adaLN_modulation.1.weight":[2*d,d],
         "final_layer.linear.weight":[v,d]}
    for i in range(nd):
        for side in ("img","txt"):
            root=f"double_blocks.{i}.{side}_"
            for key,shape in (("attn.qkv.weight",[3*d,d]),("attn.proj.weight",[d,d]),
                              ("attn.norm.query_norm.scale",[hd]),("attn.norm.key_norm.scale",[hd]),
                              ("mlp.0.weight",[2*h,d]),("mlp.2.weight",[d,h])):
                out[root+key]=shape
    for i in range(ns):
        root=f"single_blocks.{i}."
        for key,shape in (("linear1.weight",[3*d+2*h,d]),("linear2.weight",[d,d+h]),
                          ("norm.query_norm.scale",[hd]),("norm.key_norm.scale",[hd])):
            out[root+key]=shape
    return out

def validate_table(table,g=GEOMETRY,required_dtype="BF16"):
    want=profile(g)
    missing=sorted(set(want)-set(table));extra=sorted(set(table)-set(want))
    need(not missing and not extra,f"checkpoint names differ: missing={missing[:8]}, extra={extra[:8]}")
    for name,shape in want.items():
        dtype,actual,_=table[name]
        need(actual==shape and dtype==required_dtype,f"descriptor differs: {name}")
    return sum(math.prod(s) for s in want.values())

def census():
    want=profile()
    total=sum(math.prod(s) for s in want.values())
    return dict(schema="nex-klein4b-census/1",publisher=PUBLISHER,filename=FILENAME,
                expected_sha256=SHA256,tensors=len(want),parameters=total,
                expected_bf16_payload_bytes=2*total,published_file_bytes=PUBLISHED_BYTES,
                implied_header_and_prefix_bytes=PUBLISHED_BYTES-2*total,geometry=list(GEOMETRY),
                scope="transformer only; expected names from publisher source, not inspected file")

def audit(path):
    with path.open("rb") as f:
        before=stamp(f)
        need(before[2]==PUBLISHED_BYTES,"original publisher file size mismatch")
        table=index(f)
        total=validate_table(table)
        sha=digest(f)
        need(sha==SHA256,"original publisher SHA-256 mismatch")
        need(stamp(f)==before,"source changed during audit")
        return dict(census(),schema="nex-klein4b-audit/1",sha256=sha,
                    bytes=before[2],parameters=total,verified=True,
                    inference_executed=False,scope="local file identity and descriptor profile only")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path,nargs="?");a=p.parse_args()
    try:print(json.dumps(census() if a.checkpoint is None else audit(a.checkpoint),sort_keys=True))
    except (OSError,ValueError,TypeError,KeyError,OverflowError,RecursionError) as exc:p.exit(1,str(exc)+"\n")
if __name__=="__main__":main()
