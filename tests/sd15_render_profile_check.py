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
    print("PASS profile grammar: 3 valid cases, 21 refusals")
if __name__=="__main__": main()
