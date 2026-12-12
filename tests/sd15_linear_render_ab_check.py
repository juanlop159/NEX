"""Weight-free verification of the paired linear backend report contract."""
from copy import deepcopy
from sd15_linear_render_ab import compare

def main():
    base=dict(source_commit="fixed",binary_sha256="fixed",weights={"unet":"fixed"},
              platform="fixture",frame=0,status="profiled",
              job={"guidance":1,"steps":2,"linear_policy":0},wall_seconds=100,unet_seconds=80)
    opt=deepcopy(base)
    opt["job"]["linear_policy"]=1; opt["wall_seconds"]=50; opt["unet_seconds"]=40
    assert compare(base,opt)==dict(wall_ratio=2,unet_ratio=2)
    for key,value in (("source_commit","other"),("binary_sha256","other"),("weights",{}),
                      ("platform","other"),("frame",1),("status","timeout"),
                      ("job",dict(opt["job"],guidance=2)),("job",base["job"]),
                      ("wall_seconds",0),("unet_seconds",float("nan"))):
        bad=deepcopy(opt); bad[key]=value
        try: compare(base,bad)
        except AssertionError: pass
        else: raise AssertionError("invalid pair accepted: "+key)
    print("PASS linear render A/B report: one valid pair, ten refusals")
if __name__=="__main__": main()
