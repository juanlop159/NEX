"""Independent integer camera path oracle for NEX sequence tooling.

No inference, no external assets. Coordinates are signed latent pixels.
The NEX renderer is the producer; this module validates crop identity.
"""
from fractions import Fraction

def signed_round(value):
    magnitude=abs(value)
    rounded=(2*magnitude.numerator+magnitude.denominator)//(2*magnitude.denominator)
    return -rounded if value<0 else rounded

def plan(side,frames,keys,units=1,ease=0):
    assert type(ease) is int and ease in (0,1)
    assert type(units) is int and units in (1,256)
    assert type(side) is int and side in (8,16)
    assert type(frames) is int and 2<=frames<=120
    assert isinstance(keys,list) and 2<=len(keys)<=frames
    for k in keys:
        assert isinstance(k,list) and len(k)==3 and all(type(v) is int for v in k)
        assert 0<=k[0]<frames and all(abs(v)<=side*units for v in k[1:])
    assert keys[0]==[0,0,0] and keys[-1][0]==frames-1
    assert all(a[0]<b[0] for a,b in zip(keys,keys[1:]))
    coords=[]
    for a,b in zip(keys,keys[1:]):
        span=b[0]-a[0]
        for j in range(span):
            t=Fraction(j,span)
            if ease: t=t*t*(3-2*t)
            coords.append(tuple(a[i]+signed_round((b[i]-a[i])*t) for i in (1,2)))
    coords.append(tuple(keys[-1][1:]))
    assert len(coords)==frames
    min_y=min(y for y,x in coords)//units; min_x=min(x for y,x in coords)//units
    height=side+-(-max(y for y,x in coords)//units)-min_y
    width=side+-(-max(x for y,x in coords)//units)-min_x
    return dict(coords=coords,origin=(min_y,min_x),shape=(height,width))

def job_coords(job):
    frames=job["frames"]
    assert type(frames) is int and 2<=frames<=120
    assert sum(k in job for k in ("pan","camera_path","camera_path_q8"))==1
    side=job.get("latent_side",8)
    units=1
    if "camera_path_q8" in job:
        keys=job["camera_path_q8"]; units=256
    elif "camera_path" in job:
        keys=job["camera_path"]
    else:
        pan=job["pan"]
        assert isinstance(pan,list) and len(pan)==2
        keys=[[0,0,0],[frames-1,*pan]]
    ease=job.get("camera_ease",0)
    assert "camera_ease" not in job or "pan" not in job
    result=plan(side,frames,keys,units,ease)
    if "hold_frame" in job:
        i=job["hold_frame"]; assert type(i) is int and 0<=i<frames
        return [result["coords"][i]]*frames
    return result["coords"]

def reuse_sources(job):
    frames=job["frames"]
    assert type(frames) is int and 2<=frames<=120
    reuse=job.get("reuse_identical",0)
    assert type(reuse) is int and reuse in (0,1,2)
    assert reuse!=2 or "camera_path" in job or "camera_path_q8" in job
    from sd15_guidance_curve import schedule
    strengths=schedule(job)
    from sd15_conditioning_path import validate,signature
    contexts=validate(job)
    if not reuse: return list(range(frames))
    coords=job_coords(job)
    if strengths is not None: coords=[(xy,strengths[i]) for i,xy in enumerate(coords)]
    if contexts is not None: coords=[(xy,signature(contexts,job["guidance"],i)) for i,xy in enumerate(coords)]
    sources=[]
    first={}
    for i,xy in enumerate(coords):
        if reuse==2:
            sources.append(first.setdefault(xy,i))
        else:
            sources.append(sources[-1] if i and coords[i-1]==xy else i)
    return sources

def evaluated_indices(job):
    return [i for i,source in enumerate(reuse_sources(job)) if i==source]

def validate_motion_job(job):
    """Validate host-side motion flags even when reuse is disabled."""
    modes=[key for key in ("pan","camera_path","camera_path_q8") if key in job]
    assert len(modes)<=1
    reuse=job.get("reuse_identical",0)
    assert type(reuse) is int and reuse in (0,1,2)
    if modes:
        assert job["seed"]==job["end_seed"]
        job_coords(job)
        assert reuse!=2 or modes[0]!="pan"
    else:
        assert job["seed"]!=job["end_seed"]
        assert "hold_frame" not in job and "reuse_identical" not in job and "camera_ease" not in job
    return True

def camera_manifest(job,frame):
    mode="camera_path_q8" if "camera_path_q8" in job else "camera_path"
    keys=job[mode]
    units=256 if mode=="camera_path_q8" else 1
    p=plan(job.get("latent_side",8),job["frames"],keys,units,job.get("camera_ease",0))
    y,x=job_coords(job)[frame]
    my,mx=p["origin"]
    suffix="_q8" if units==256 else ""
    result={"noise_mode":"world-keyframes-q8" if units==256 else "world-keyframes",
            "camera_keys":len(keys),"camera_source_frames":reuse_sources(job),
            "world_height":p["shape"][0],"world_width":p["shape"][1],
            "crop_y"+suffix:y-units*my,"crop_x"+suffix:x-units*mx}
    if job.get("camera_ease",0): result["camera_ease"]=1
    return result

def verify_camera_manifest(job,manifest,frame=0):
    from sd15_guidance_curve import verify_manifest
    verify_manifest(job,manifest,frame)
    from sd15_conditioning_path import active,verify_manifest as verify_context
    verify_context(job,manifest,reuse_sources(job) if active(job) else [],frame)
    if "camera_path" not in job and "camera_path_q8" not in job:
        return
    assert manifest.get("camera_ease",0)==job.get("camera_ease",0)
    assert type(manifest.get("camera_ease",0)) is int
    for key,expected in camera_manifest(job,frame).items():
        value=manifest[key]
        assert type(value) is type(expected) and value==expected,key
        if isinstance(value,list): assert all(type(v) is int for v in value)

def authoring_manifest(job):
    side=job["side"]; frames=job["frames"]; units=job["units"]; ease=job["ease"]
    hold=job["hold"]; reuse=job["reuse"]
    assert type(hold) is int and -1<=hold<frames
    p=plan(side,frames,job["keys"],units,ease)
    j=dict(frames=frames,latent_side=side,camera_ease=ease,reuse_identical=reuse)
    j["camera_path_q8" if units==256 else "camera_path"]=job["keys"]
    if hold>=0: j["hold_frame"]=hold
    from sd15_guidance_curve import schedule
    for key in ("guidance","guidance_rescale_keys_q8","guidance_rescale_ease","guidance_rescale"):
        if key in job: j[key]=job[key]
    assert "guidance_rescale" not in job
    values=schedule(j)
    coords=job_coords(j); sources=reuse_sources(j)
    my,mx=p["origin"]; h,w=p["shape"]
    rows=[[i,y-units*my,x-units*mx,sources[i]] for i,(y,x) in enumerate(coords)]
    count=sum(i==v for i,v in enumerate(sources))
    result=dict(schema="nex-camera-plan/1",units=units,ease=ease,world_height=h,world_width=w,
                frames=rows,evaluated_frames=count,reused_frames=frames-count)
    if values is not None:
        steps=job["steps"]; assert type(steps) is int and 2<=steps<=32
        for row,value in zip(rows,values): row.append(value)
        result.update(schema="nex-camera-plan/2",guidance_rescale_curve_q8=values,
                      guidance_rescale_ease=job.get("guidance_rescale_ease",0),
                      unet_calls=2*steps,sequence_unet_calls=2*steps*count)
    return result
