#!/usr/bin/env python3
"""Independent original-weight FP64 end-to-end trajectory and RGB gate.
Run after the actual NEX staged image exists; no NEX inference in this oracle."""
import argparse,json,math,pathlib,statistics,subprocess
from PIL import Image
from sd15_journey_resume import hash_state,load_state
from sd15_creator_resume import CLIP_SHA,UNET_SHA,DECODER_SHA,ROOT,digest
from clip_sd15_check import reference as clip_ref
from sd15_unet_check import reference as unet_ref
from taesd_check import reference as decoder_ref

def noise(seed,n):
    out=[]
    for _ in range((n+1)//2):
        seed=seed*16807%2147483647; u=seed/2147483647
        seed=seed*16807%2147483647; v=seed/2147483647
        r=math.sqrt(-2*math.log(u)); t=2*math.pi*v
        out.extend((r*math.cos(t),r*math.sin(t)))
    return out[:n]

def compare(got,want,label,abs_tol=1e-9,rel_tol=1e-8):
    assert len(got)==len(want),label
    error=0.
    for i,(a,b) in enumerate(zip(got,want)):
        assert math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,abs_tol=abs_tol,rel_tol=rel_tol),(label,i,a,b)
        error=max(error,abs(a-b))
    return dict(values=len(got),max_abs_error=error)

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("clip","unet","decoder","work","report"):
        ap.add_argument("--"+name,type=pathlib.Path,required=True)
    ap.add_argument("--state-dir",type=pathlib.Path)
    a=ap.parse_args(); clip,unet,decoder,work=(getattr(a,n).resolve() for n in ("clip","unet","decoder","work"))
    assert digest(clip)==CLIP_SHA and digest(unet)==UNET_SHA and digest(decoder)==DECODER_SHA and not a.report.exists()
    render=json.loads((work/"render-report.json").read_bytes()); identity=render["identity"]
    assert render["status"]=="rendered_unverified"
    assert identity["source_commit"]==subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    assert identity["clip_sha256"]==CLIP_SHA and identity["unet_sha256"]==UNET_SHA and identity["decoder_sha256"]==DECODER_SHA
    assert 1<=identity["guidance"]<=30 and identity["latent_side"] in (8,16) and 2<=identity["steps"]<=32
    scale=identity["guidance"]
    strength=identity.get("guidance_rescale",0)
    assert type(strength) in (int,float) and 0<=strength<=1 and (not strength or scale>1)
    side=identity["latent_side"]
    state_dir=work if a.state_dir is None else a.state_dir.resolve(strict=True)
    state=load_state(state_dir/"trajectory.json",identity); steps=identity["steps"]
    assert state["step"]==steps and len(state["history"])==steps and state["unet"] is None
    assert render["state_sha256"]==hash_state(state) and render["latent_sha256"]==hash_state(state["latent"])
    assert digest(work/"sd15.png")==render["image_sha256"]
    x=noise(identity["seed"],side*side*4); initial=compare(state["initial_latent"],x,"initial noise")
    ctx=clip_ref(clip,0,ids_override=identity["ids"],return_values=True)
    context=compare(state["context"],ctx,"CLIP context")
    if scale!=1:
        neg=clip_ref(clip,0,ids_override=identity["negative_ids"],return_values=True)
        negative_context=compare(state["negative_context"],neg,"negative CLIP context")
        assert state["negative_epsilon"] is None and state["negative_trace"] is None
    alphas=[]; prod=1.; lo=math.sqrt(.00085); hi=math.sqrt(.012)
    for i in range(1000):
        prod*=1-(lo+(hi-lo)*i/999)**2; alphas.append(prod)
    times=[(steps-1-i)*(1000//steps)+1 for i in range(steps)]
    records=[]
    for i,t in enumerate(times):
        result=unet_ref(unet,0,initial=x,context=ctx,timestep=t,side=side); e=result[96:]; h=state["history"][i]
        assert h["step"]==i and h["epsilon_sha256"]==hash_state(h["epsilon"]) and h["latent_sha256"]==hash_state(h["latent"])
        assert h["stage_trace"][::3]==result[:96:3]
        stage=compare(h["stage_trace"],result[:96],f"step {i} stage trace")
        branch={}
        if scale!=1:
            nr=unet_ref(unet,0,initial=x,context=neg,timestep=t,side=side)
            u=nr[96:]
            assert h["negative_stage_trace"][::3]==nr[:96:3]
            assert h["negative_epsilon_sha256"]==hash_state(h["negative_epsilon"])
            assert h["positive_epsilon_sha256"]==hash_state(h["positive_epsilon"])
            branch=dict(negative_stage=compare(h["negative_stage_trace"],nr[:96],f"step {i} negative trace"),
                negative_epsilon=compare(h["negative_epsilon"],u,f"step {i} negative epsilon"),
                positive_epsilon=compare(h["positive_epsilon"],e,f"step {i} positive epsilon"))
            positive=e
            e=[a+scale*(b-a) for a,b in zip(u,positive)]
            if strength:
                sigma=statistics.pstdev(e); target=statistics.pstdev(positive)
                if sigma>1e-12: e=[(1-strength)*q+strength*(q/sigma)*target for q in e]
        eps=compare(h["epsilon"],e,f"step {i} epsilon")
        prev=times[i+1] if i+1<steps else 0; at,aprev=alphas[t],alphas[prev]
        x=[math.sqrt(aprev)*((v-math.sqrt(1-at)*q)/math.sqrt(at))+math.sqrt(1-aprev)*q for v,q in zip(x,e)]
        latent=compare(h["latent"],x,f"step {i} latent")
        records.append(dict(step=i,timestep=t,stage=stage,epsilon=eps,latent=latent,**branch))
    final=compare(state["latent"],x,"final latent"); assert state["latent"]==state["history"][-1]["latent"]
    rgb=decoder_ref(decoder,side,latent_override=x,return_values=True)
    expected=bytes(math.floor(255*max(0,min(1,v))+.5) for v in rgb)
    with Image.open(work/"sd15.png") as img:
        assert img.size==(side*8,side*8); got=img.convert("RGB").tobytes()
    assert len(got)==len(expected)==side*side*64*3
    mismatch=sum(a!=b for a,b in zip(got,expected)); assert mismatch==0,("RGB mismatches",mismatch)
    report=dict(schema="nex-sd15-creator-parity/1",status="pass",identity=identity,initial_noise=initial,clip=context,steps=records,
                final_latent=final,exact_rgb_bytes=len(got),image_sha256=render["image_sha256"],
                scope=f"{side*8}x{side*8} explicit-token guidance={scale}, rescale={strength} original-weight pipeline; no semantic quality, full-resolution or speed claim")
    if scale!=1: report["negative_clip"]=negative_context
    with a.report.open("x") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
