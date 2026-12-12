"""Independent explicit CLIP keyframe planner; no model inference."""
from fractions import Fraction

def ids(values):
    assert isinstance(values,list) and 1<=len(values)<=77
    assert all(type(v) is int and 0<=v<49408 for v in values)
    return tuple(values)

def plan(frames,base,keys=None,ease=0):
    assert type(frames) is int and 2<=frames<=120
    assert type(ease) is int and ease in (0,1)
    initial=ids(base)
    if keys is None: return [initial],[(0,0,0)]*frames
    assert isinstance(keys,list) and 2<=len(keys)<=min(8,frames)
    unique=[]; anchors=[]; prev=-1
    for key in keys:
        assert isinstance(key,list) and len(key)==2
        frame,values=key
        assert type(frame) is int and prev<frame<frames
        token=ids(values); assert len(token)==len(initial)
        if token not in unique: unique.append(token)
        anchors.append((frame,unique.index(token))); prev=frame
    assert anchors[0]==(0,0) and unique[0]==initial and prev==frames-1
    desc=[]
    for (a,left),(b,right) in zip(anchors,anchors[1:]):
        for i in range(a,b):
            t=Fraction(i-a,b-a)
            if ease: t=t*t*(3-2*t)
            alpha=256*t
            q=(2*alpha.numerator+alpha.denominator)//(2*alpha.denominator)
            if q==256: desc.append((right,right,0))
            elif q==0 or left==right: desc.append((left,left,0))
            else: desc.append((left,right,q))
    desc.append((anchors[-1][1],anchors[-1][1],0))
    return unique,desc

def active(job):
    return "positive_context_keys" in job or "negative_context_keys" in job

def validate(job):
    if not active(job):
        assert "conditioning_ease" not in job
        return None
    flag=job.get("prompt_files",0)
    assert type(flag) is int and flag==0
    assert job.get("kv_across_frames",0)==0
    scale=job["guidance"]
    assert type(scale) in (int,float) and 0<=scale<=30
    ease=job.get("conditioning_ease",0)
    frames=job["frames"]
    for k in ("positive_context_keys","negative_context_keys"):
        if k in job: assert isinstance(job[k],list)
    p=plan(frames,job["positive_ids"],job.get("positive_context_keys"),ease)
    n=plan(frames,job["negative_ids"],job.get("negative_context_keys"),ease)
    return p,n

def signature(plans,scale,frame):
    if plans is None: return ()
    p,n=plans
    return ((p[1][frame],) if scale!=0 else ())+((n[1][frame],) if scale!=1 else ())

def frame_calls(plans,scale,frame):
    return sum(1 if a==b else 2 for a,b,q in signature(plans,scale,frame))

def bank_calls(plans,scale):
    p,n=plans
    return (len(p[0]) if scale!=0 else 0)+(len(n[0]) if scale!=1 else 0)

def blend(a,b,q):
    assert type(q) is int and 0<=q<=256 and len(a)==len(b)>0
    if q==0: return a
    if q==256: return b
    t=q/256
    return [(1-t)*x+t*y for x,y in zip(a,b)]

def manifest_fields(job,sources,frame=0,batch=False):
    plans=validate(job)
    if plans is None: return {}
    p,n=plans; scale=job["guidance"]
    out=dict(positive_context_descriptors=[list(d) for d in p[1]],
             negative_context_descriptors=[list(d) for d in n[1]],
             positive_unique_contexts=len(p[0]),negative_unique_contexts=len(n[0]),
             frame_clip_calls=frame_calls(plans,scale,frame),
             sequence_cold_clip_calls=sum(frame_calls(plans,scale,i) for i,source in enumerate(sources) if source==i))
    if job.get("conditioning_ease",0): out["conditioning_ease"]=1
    if batch: out["clip_calls"]=bank_calls(plans,scale)
    return out

def verify_manifest(job,manifest,sources,frame=0):
    expected=manifest_fields(job,sources,frame,"fps" in manifest)
    fields=("positive_context_descriptors","negative_context_descriptors","positive_unique_contexts",
            "negative_unique_contexts","frame_clip_calls","sequence_cold_clip_calls","conditioning_ease")
    for key in fields:
        if key not in expected: assert key not in manifest,key
    for key,value in expected.items():
        got=manifest[key]
        assert type(got) is type(value) and got==value,key
        if isinstance(value,list):
            assert all(isinstance(d,list) and len(d)==3 and all(type(v) is int for v in d) for d in got)
    return expected
