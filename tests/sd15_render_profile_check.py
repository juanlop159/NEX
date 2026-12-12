"""Weight-free profile grammar and accounting tests."""
import json
from sd15_render_profile import parse

def main():
    if not __debug__: raise SystemExit("assertions required")
    for scale in (0,1,7.5):
        job=dict(steps=2,guidance=scale)
        plan=dict(width=64,height=64,unet_calls=2 if scale in (0,1) else 4)
        lines=["NEX-RENDER-PROFILE/1","CLIP 1.5","OPEN 0.5"]
        for step in range(2):
            lines.append(f"STEP {step}")
            for _ in range(plan["unet_calls"]//2):
                lines.extend(f"STAGE {i} 256 {i/8}" for i in range(1,33))
            lines.append("DDIM 0.25")
        lines+=["DECODE 3","PNG 0.125",json.dumps(plan)]
        r=parse(lines,job,plan)
        assert len(r["stages"])==32*plan["unet_calls"]
        assert r["unet_seconds"]==66*plan["unet_calls"]
        assert r["ddim_seconds"]==.5 and r["decode_seconds"]==3
        assert r["stage_ranking"][0]["stage"]==32
        branches={s["branch"] for s in r["stages"]}
        assert branches==({"negative"} if scale==0 else {"positive"} if scale==1 else {"positive","negative"})
        for i,replacement in ((0,"invalid"),(1,"CLIP nan"),(3,"STEP 1"),
                              (4,"STAGE 2 256 1"),(5,"STAGE 2 256 -1"),
                              (-1,json.dumps(dict(plan,width=128)))):
            bad=lines.copy(); bad[i]=replacement
            try: parse(bad,job,plan)
            except (AssertionError,ValueError,IndexError): pass
            else: raise AssertionError("invalid profile accepted")
        wrong=dict(plan,unet_calls=plan["unet_calls"]+2)
        bad=lines[:-1]+[json.dumps(wrong)]
        try: parse(bad,job,wrong)
        except AssertionError: pass
        else: raise AssertionError("matching manifests with wrong invocation count accepted")
        cached_job=dict(job,weight_cache_bytes=120)
        cached_plan=dict(plan,weight_cache_bytes=120)
        cached=lines[:-1]+["WEIGHT_CACHE 1 120 1 3 30",json.dumps(cached_plan)]
        r=parse(cached,cached_job,cached_plan)
        assert r["weight_cache"]==dict(entries=1,logical_bytes=120,hits=1,misses=3,avoided_source_bytes=30)
        for invalid in ("WEIGHT_CACHE 513 120 1 3 30",
                        "WEIGHT_CACHE 1 128 1 3 30",
                        "WEIGHT_CACHE 1 120 1 0 30",
                        "WEIGHT_CACHE 1 120 1 3 0",
                        "WEIGHT_CACHE 0 0 1 3 30",
                        "WEIGHT_CACHE 1 121 1 3 30",
                        "WEIGHT_CACHE 1 120 0 3 30"):
            bad=cached[:-2]+[invalid,cached[-1]]
            try: parse(bad,cached_job,cached_plan)
            except (AssertionError,ValueError,IndexError): pass
            else: raise AssertionError("invalid cache telemetry accepted")
    # Last fixture uses dual context; compare the same stage trace with a
    # nonzero rescale manifest and reject a missing or misrepresented option.
    active=dict(job,guidance_rescale=1)
    active_plan=dict(plan,guidance_rescale=1)
    valid=lines[:-1]+[json.dumps(active_plan)]
    assert parse(valid,active,active_plan)["guidance_rescale"]==1
    for invalid_job,invalid_plan,emitted in (
        (active,plan,plan),
        (dict(active,guidance=1),active_plan,active_plan),
        (dict(active,guidance_rescale=True),active_plan,active_plan),
        (active,dict(active_plan,guidance_rescale=True),active_plan),
        (active,active_plan,dict(active_plan,guidance_rescale=True)),
        (dict(active,guidance_rescale=1.1),active_plan,active_plan)):
        try: parse(lines[:-1]+[json.dumps(emitted)],invalid_job,invalid_plan)
        except (AssertionError,ValueError,IndexError): pass
        else: raise AssertionError("invalid rescale evidence accepted")
    curve=dict(job,frames=3,guidance_rescale_keys_q8=[[0,0],[2,256]])
    curve_plan=dict(plan,frame=1,guidance_rescale_curve_q8=[0,128,256],guidance_rescale=.5)
    assert parse(lines[:-1]+[json.dumps(curve_plan)],curve,curve_plan)["guidance_rescale"]==.5
    for bad in (dict(curve_plan,guidance_rescale=1),dict(curve_plan,guidance_rescale_curve_q8=[False,128,256]),
                dict(curve_plan,frame=2),dict(curve_plan,guidance_rescale_ease=1)):
        try: parse(lines[:-1]+[json.dumps(bad)],curve,curve_plan)
        except (AssertionError,ValueError,IndexError): pass
        else: raise AssertionError("invalid curve profile accepted")
    print("PASS profile grammar: 8 valid cases, 52 refusals")
if __name__=="__main__": main()
