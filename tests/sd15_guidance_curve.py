"""Independent Q8 guidance schedule and manifest validation (no inference)."""
from fractions import Fraction

def plan(frames,keys,ease=0):
    assert type(frames) is int and 2<=frames<=120
    assert type(ease) is int and ease in (0,1)
    assert isinstance(keys,list) and 2<=len(keys)<=frames
    for k in keys:
        assert isinstance(k,list) and len(k)==2 and all(type(v) is int for v in k)
        assert 0<=k[0]<frames and 0<=k[1]<=256
    assert keys[0][0]==0 and keys[-1][0]==frames-1
    assert all(a[0]<b[0] for a,b in zip(keys,keys[1:]))
    out=[]
    for a,b in zip(keys,keys[1:]):
        span=b[0]-a[0]
        for j in range(span):
            t=Fraction(j,span)
            if ease: t=t*t*(3-2*t)
            delta=(b[1]-a[1])*t
            v=abs(delta)
            rounded=(2*v.numerator+v.denominator)//(2*v.denominator)
            out.append(a[1]+(-rounded if delta<0 else rounded))
    out.append(keys[-1][1])
    return out

def schedule(job):
    if "guidance_rescale_keys_q8" in job:
        assert "guidance_rescale" not in job
        scale=job["guidance"]
        assert type(scale) in (int,float) and 1<scale<=30
        return plan(job["frames"],job["guidance_rescale_keys_q8"],job.get("guidance_rescale_ease",0))
    assert "guidance_rescale_ease" not in job
    strength=job.get("guidance_rescale",0)
    assert type(strength) in (int,float) and 0<=strength<=1
    if strength:
        scale=job["guidance"]
        assert type(scale) in (int,float) and 1<scale<=30
    return None

def strength_at(job,frame):
    values=schedule(job)
    if values is None: return job.get("guidance_rescale",0)
    assert type(frame) is int and 0<=frame<len(values)
    return values[frame]/256

def verify_manifest(job,manifest,frame=0):
    values=schedule(job)
    if values is None:
        assert "guidance_rescale_curve_q8" not in manifest and "guidance_rescale_ease" not in manifest
    else:
        got=manifest["guidance_rescale_curve_q8"]
        assert isinstance(got,list) and all(type(v) is int for v in got) and got==values
        ease=job.get("guidance_rescale_ease",0)
        assert type(manifest.get("guidance_rescale_ease",0)) is int
        assert manifest.get("guidance_rescale_ease",0)==ease
    strength=strength_at(job,frame)
    got=manifest.get("guidance_rescale",0)
    assert type(got) in (int,float) and got==strength
    if strength: assert "guidance_rescale" in manifest
    return strength
