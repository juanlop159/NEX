"""Compare completed audited NEX batches with cross-frame KV off/on.
Compare only matched real-weight reports and independently decoded frame RGB.
No claim about physical SSD traffic or learned motion.
"""
import argparse
import json
import math
import pathlib
from sd15_transition_render import sha
from render_process import RSS_SCOPE
from sd15_batch_audit import evaluated_indices
from sd15_batch_evidence import read_json,verify

def compare(a,b):
    for key in ("source_commit","binary_sha256","weights","platform","phase"):
        assert a[key]==b[key],key
    assert a["phase"] in ("batch","full")
    for r in (a,b):
        assert r["status"]=="pass" and r["tracked_worktree_clean"] is True
    x=dict(a["job"]); y=dict(b["job"])
    off=x.pop("kv_across_frames",0); on=y.pop("kv_across_frames",0)
    assert type(off) is type(on) is int and off==0 and on==1
    assert x==y and type(x["kv_cache_bytes"]) is int and 0<x["kv_cache_bytes"]<=67108864
    indices=evaluated_indices(x)
    ma=dict(a["manifest"]); mb=dict(b["manifest"])
    flag=mb.pop("kv_across_frames")
    assert type(flag) is int and flag==1
    planned=mb.pop("planned_kv_pairs")
    retained=mb.pop("planned_kv_bytes")
    assert type(retained) is int and 0<retained<=x["kv_cache_bytes"] and retained%8==0
    extra=mb.pop("planned_extra_avoided_kv_pairs")
    assert ma==mb
    for m in (ma,mb):
        assert type(m["frames"]) is int and m["frames"]==x["frames"]
        calls=m["unet_calls"]
        assert type(calls) is int and 2<=calls<=64
        assert type(m["sequence_unet_calls"]) is int and m["sequence_unet_calls"]==calls*len(indices)
        assert type(m.get("evaluated_frames",m["frames"])) is int
        assert m.get("evaluated_frames",m["frames"])==len(indices)
    assert type(planned) is int and 1<=planned<=32
    assert type(extra) is int
    aa=a["batch_audit"]; bb=b["batch_audit"]
    for audit in (aa,bb):
        for key in ("evaluated_frames","retained_pairs_per_frame","extra_avoided_kv_pairs"):
            assert type(audit[key]) is int,key
    n=aa["evaluated_frames"]
    assert n==bb["evaluated_frames"]==len(indices) and n>1
    assert aa["retained_pairs_per_frame"]==bb["retained_pairs_per_frame"]==planned and planned>0
    assert aa["extra_avoided_kv_pairs"]==0 and bb["extra_avoided_kv_pairs"]==extra==planned*(n-1)
    evaluated=0
    for i,(f,g) in enumerate(zip(aa["frames"],bb["frames"])):
        assert f["frame"]==g["frame"]==i and f["evaluated"]==g["evaluated"]
        for entry in (f,g):
            assert type(entry["evaluated"]) is bool
            assert all(type(entry[k]) is int for k in ("frame","prior_pairs","filled_pairs"))
        ran=f["evaluated"]
        assert ran==(i in indices)
        assert f["prior_pairs"]==0 and f["filled_pairs"]==planned*ran
        assert g["prior_pairs"]==(planned if ran and evaluated else 0)
        assert g["filled_pairs"]==planned*ran
        evaluated+=int(ran)
    assert evaluated==n
    assert len(aa["frames"])==len(bb["frames"])==x["frames"]
    def metric(r):
        found=[m for m in r["timings"] if m.get("kind")=="audited_batch"]
        assert len(found)==1
        m=found[0]
        assert m["status"]=="completed" and type(m["returncode"]) is int and m["returncode"]==0 and m["peak_rss_scope"]==RSS_SCOPE
        assert type(m["peak_rss_bytes"]) is int and m["peak_rss_bytes"]>0
        assert type(m["wall_seconds"]) in (int,float)
        assert math.isfinite(m["wall_seconds"]) and m["wall_seconds"]>0
        return m
    a0=metric(a); b0=metric(b)
    return dict(extra_avoided_kv_pairs=extra,wall_ratio=a0["wall_seconds"]/b0["wall_seconds"],
                rss_ratio=b0["peak_rss_bytes"]/a0["peak_rss_bytes"],
                rss_delta_bytes=b0["peak_rss_bytes"]-a0["peak_rss_bytes"])

def main():
    if not __debug__: raise SystemExit("assertions required")
    from nexvm_native import png_pixels
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=pathlib.Path,required=True)
    p.add_argument("--candidate",type=pathlib.Path,required=True)
    p.add_argument("--report",type=pathlib.Path,required=True)
    args=p.parse_args()
    a=read_json(args.reference/"report.json")
    b=read_json(args.candidate/"report.json")
    result=compare(a,b)
    reference_evidence=verify(args.reference,a)
    candidate_evidence=verify(args.candidate,b)
    count=a["job"]["frames"]
    assert len(a["frame_sha256"])==len(b["frame_sha256"])==count
    for i in range(count):
        name=f"frame_{i:03d}.png"
        pa=args.reference/"sequence"/name; pb=args.candidate/"sequence"/name
        assert sha(pa)==a["frame_sha256"][i] and sha(pb)==b["frame_sha256"][i]
        assert png_pixels(pa.read_bytes())==png_pixels(pb.read_bytes()),name
    for root,r in ((args.reference,a),(args.candidate,b)):
        assert sha(root/"sequence/sequence.avi")==r["avi_sha256"]
    result.update(status="pass",exact_rgb_frames=count,source_commit=a["source_commit"],
                  reference_report_sha256=sha(args.reference/"report.json"),
                  candidate_report_sha256=sha(args.candidate/"report.json"),
                  reference_evidence=reference_evidence,candidate_evidence=candidate_evidence,
                  scope="one matched batch pair, reconciled logs and media; no independent FP64 or perceptual claim")
    with args.report.open("x") as f: json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
