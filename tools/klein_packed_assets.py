"""Prepare/verify the two publisher-named IO sidecars for an audited Klein 4B file."""
import argparse
import json
from pathlib import Path
from klein_checkpoint_audit import audit,GEOMETRY,SHA256
from pack_feature_major import run,need

def groups(g=GEOMETRY):
    _,_,_,_,_,nd,ns=g
    return ([f"double_blocks.{i}.{side}_{tail}" for i in range(nd)
             for side in ("img","txt") for tail in ("attn.proj.weight","mlp.2.weight")],
            [f"single_blocks.{i}.linear2.weight" for i in range(ns)])

def prepare(mode,source,double,single):
    original=audit(source)
    paths=[double,single]
    need(double.resolve()!=single.resolve(),"sidecar paths must differ")
    if mode=="pack":
        need(all(not p.exists() and not p.is_symlink() for p in paths),"sidecar already exists")
    reports=[]
    for dest,names in zip(paths,groups()):
        report=run(mode,source,dest,names)
        need(report["source_sha256"]==SHA256,"source identity changed")
        reports.append(report)
    return dict(schema="nex-klein-packed/1",checkpoint=original,sidecars=reports,
                inference_executed=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("plan","pack","verify"))
    p.add_argument("source",type=Path,nargs="?");p.add_argument("double",type=Path,nargs="?");p.add_argument("single",type=Path,nargs="?")
    a=p.parse_args()
    try:
        if a.mode=="plan":
            from klein_checkpoint_audit import profile
            import math
            shape=profile();names=groups()
            result=dict(schema="nex-klein-packed-plan/1",groups=names,
                        additional_bf16_payload_bytes=[sum(2*math.prod(shape[k]) for k in group) for group in names])
        else:
            need(a.source is not None and a.double is not None and a.single is not None,"explicit paths required")
            result=prepare(a.mode,a.source,a.double,a.single)
        print(json.dumps(result,sort_keys=True))
    except (OSError,ValueError,TypeError,KeyError,OverflowError,RecursionError) as exc:p.exit(1,str(exc)+"\n")
if __name__=="__main__":main()
