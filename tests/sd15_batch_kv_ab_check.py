"""Weight-free report comparison checks; no inference timings are claimed."""
from copy import deepcopy
from sd15_batch_kv_ab import compare
from render_process import RSS_SCOPE

def main():
    a=dict(source_commit="fixed",binary_sha256="binary",weights={"unet":"fixed"},
           platform="test",phase="batch",status="pass",tracked_worktree_clean=True,
           job=dict(frames=3,kv_cache_bytes=67108864),
           manifest=dict(frames=3,unet_calls=2,sequence_unet_calls=6),
           batch_audit=dict(evaluated_frames=3,retained_pairs_per_frame=16,extra_avoided_kv_pairs=0,
                            frames=[dict(frame=i,evaluated=True,prior_pairs=0,filled_pairs=16) for i in range(3)]),
           timings=[dict(kind="audited_batch",status="completed",returncode=0,
                         peak_rss_scope=RSS_SCOPE,peak_rss_bytes=1000000,wall_seconds=100)])
    b=deepcopy(a)
    b["job"]["kv_across_frames"]=1
    b["manifest"].update(kv_across_frames=1,planned_kv_pairs=16,planned_kv_bytes=15375360,
                         planned_extra_avoided_kv_pairs=32)
    b["batch_audit"]["extra_avoided_kv_pairs"]=32
    for f in b["batch_audit"]["frames"][1:]: f["prior_pairs"]=16
    b["timings"][0].update(peak_rss_bytes=1500000,wall_seconds=80)
    assert compare(a,b)==dict(extra_avoided_kv_pairs=32,wall_ratio=1.25,rss_ratio=1.5,rss_delta_bytes=500000)
    for path,value in ((("source_commit",),"other"),(("tracked_worktree_clean",),False),
                       (("job","frames"),4),(("job","kv_across_frames"),0),
                       (("manifest","sequence_unet_calls"),4),
                       (("batch_audit","extra_avoided_kv_pairs"),31),
                       (("batch_audit","frames",1,"prior_pairs"),0),
                       (("batch_audit","frames",1,"filled_pairs"),15),
                       (("timings",0,"peak_rss_scope"),"aggregate"),
                       (("timings",0,"peak_rss_bytes"),0),
                       (("timings",0,"wall_seconds"),float("nan")),
                       (("timings",0,"status"),"timeout"),
                       (("batch_audit","frames",1,"evaluated"),1),
                       (("batch_audit","frames",0,"frame"),False),
                       (("batch_audit","frames",0,"prior_pairs"),False),
                       (("batch_audit","frames",1,"filled_pairs"),16.0),
                       (("batch_audit","retained_pairs_per_frame"),16.0),
                       (("manifest","planned_kv_bytes"),67108872),
                       (("manifest","planned_kv_bytes"),15375361),
                       (("manifest","planned_kv_pairs"),16.0),
                       (("manifest","planned_extra_avoided_kv_pairs"),32.0),
                       (("manifest","kv_across_frames"),True),
                       (("job","kv_across_frames"),True),
                       (("timings",0,"wall_seconds"),True),
                       (("timings",0,"returncode"),False)):
        bad=deepcopy(b); node=bad
        for key in path[:-1]: node=node[key]
        node[path[-1]]=value
        try: compare(a,bad)
        except (AssertionError,ValueError,KeyError): pass
        else: raise AssertionError("invalid pair accepted: "+str(path))
    # Even matching reports must not claim an evaluation schedule
    # inconsistent with the actual pan or call count.
    for key,value in (("sequence_unet_calls",8),("unet_calls",2.0),("frames",3.0)):
        aa=deepcopy(a); bb=deepcopy(b)
        aa["manifest"][key]=bb["manifest"][key]=value
        try: compare(aa,bb)
        except AssertionError: pass
        else: raise AssertionError("matched false manifest accepted: "+key)
    aa=deepcopy(a); bb=deepcopy(b)
    for r in (aa,bb): r["job"].update(pan=[0,1],reuse_identical=1)
    try: compare(aa,bb)
    except AssertionError: pass
    else: raise AssertionError("false matched crop schedule accepted")
    print("PASS batch KV A/B: one matched report pair, 29 refusals")
if __name__=="__main__": main()
