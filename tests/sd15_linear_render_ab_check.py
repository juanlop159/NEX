"""Weight-free verification of the paired linear backend report contract."""
from copy import deepcopy
from sd15_linear_render_ab import compare
from render_process import RSS_SCOPE

def main():
    base=dict(schema="nex-render-profile/2",peak_rss_scope=RSS_SCOPE,peak_rss_bytes=1000000,source_commit="fixed",binary_sha256="fixed",weights={"unet":"fixed"},
              platform="fixture",frame=0,status="profiled",
              job={"guidance":1,"steps":2,"linear_policy":0},wall_seconds=100,unet_seconds=80)
    opt=deepcopy(base)
    opt["job"]["linear_policy"]=1; opt["wall_seconds"]=50; opt["unet_seconds"]=40
    opt["peak_rss_bytes"]=1500000
    assert compare(base,opt)==dict(wall_ratio=2,unet_ratio=2,rss_ratio=1.5,rss_delta_bytes=500000)
    for key,value in (("source_commit","other"),("binary_sha256","other"),("weights",{}),
                      ("platform","other"),("frame",1),("status","timeout"),
                      ("job",dict(opt["job"],guidance=2)),("job",base["job"]),
                      ("wall_seconds",0),("unet_seconds",float("nan")),
                      ("schema","nex-render-profile/1"),("peak_rss_scope","aggregate"),
                      ("peak_rss_bytes",0),("peak_rss_bytes",True),("peak_rss_bytes",1.5)):
        bad=deepcopy(opt); bad[key]=value
        try: compare(base,bad)
        except AssertionError: pass
        else: raise AssertionError("invalid pair accepted: "+key)
    cached=deepcopy(base)
    cached["job"]["weight_cache_bytes"]=120
    cached["weight_cache"]=dict(logical_bytes=120,hits=1,misses=3,avoided_source_bytes=30,entries=1)
    cached["wall_seconds"]=80; cached["unet_seconds"]=40
    cached["peak_rss_bytes"]=750000
    assert compare(base,cached,120)==dict(wall_ratio=1.25,unet_ratio=2,rss_ratio=.75,rss_delta_bytes=-250000)
    for bad in (dict(cached,job=dict(cached["job"],linear_policy=1)),
                dict(cached,weight_cache=dict(logical_bytes=128)),
                dict(cached,job=dict(cached["job"],weight_cache_bytes=121))):
        try: compare(base,bad,120)
        except AssertionError: pass
        else: raise AssertionError("unmatched cache A/B accepted")
    print("PASS render A/B report: two valid pairs, eighteen refusals")
if __name__=="__main__": main()
