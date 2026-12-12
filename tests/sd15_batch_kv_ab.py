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

def compare(a,b):
    for key in ("source_commit","binary_sha256","weights","platform","phase"):
        assert a[key]==b[key],key
    assert a["phase"] in ("batch","full")
    for r in (a,b):
        assert r["status"]=="pass" and r["tracked_worktree_clean"] is True
    x=dict(a["job"]); y=dict(b["job"])
    assert x.pop("kv_across_frames",0)==0 and y.pop("kv_across_frames",0)==1
    assert x==y and x["kv_cache_bytes"]>0
    ma=dict(a["manifest"]); mb=dict(b["manifest"])
    assert mb.pop("kv_across_frames")==1
    planned=mb.pop("planned_kv_pairs")
    mb.pop("planned_kv_bytes")
    extra=mb.pop("planned_extra_avoided_kv_pairs")
    assert ma==mb
    aa=a["batch_audit"]; bb=b["batch_audit"]
    n=aa["evaluated_frames"]
    assert n==bb["evaluated_frames"] and n>1
    assert aa["retained_pairs_per_frame"]==bb["retained_pairs_per_frame"]==planned and planned>0
    assert aa["extra_avoided_kv_pairs"]==0 and bb["extra_avoided_kv_pairs"]==extra==planned*(n-1)
    evaluated=0
    for i,(f,g) in enumerate(zip(aa["frames"],bb["frames"])):
        assert f["frame"]==g["frame"]==i and f["evaluated"]==g["evaluated"]
        assert type(f["evaluated"]) is bool
        ran=f["evaluated"]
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
        assert m["status"]=="completed" and m["returncode"]==0 and m["peak_rss_scope"]==RSS_SCOPE
        assert type(m["peak_rss_bytes"]) is int and m["peak_rss_bytes"]>0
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
    a=json.loads((args.reference/"report.json").read_text())
    b=json.loads((args.candidate/"report.json").read_text())
    result=compare(a,b)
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
                  scope="one matched batch pair; no independent FP64 or perceptual claim")
    with args.report.open("x") as f: json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
