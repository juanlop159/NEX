"""Schedule independent motion fields before SD refinement and decoder guidance."""
import hashlib
import json
import math
import subprocess

import numpy as np
from render import HERE, vector
from worker import integer, require


def rows(job):
    spec = job['layers']
    w,h = job['width'],job['height']
    require(type(spec) is dict and set(spec)=={'restart','features','fields'}
            and job['share']==0 and not set(job)&{'memory','joint','head','surface','hand','digit','pin','acuity'},
            'layers require an independent trajectory')
    require(integer(spec['restart'],math.ceil(job['steps']*.55),job['steps']-2)
            and type(spec['features']) in (float,int) and 0<=spec['features']<=.9,
            'invalid layer restart or decoder guidance')
    fields = spec['fields']
    require(type(fields) is list and 1<=len(fields)<=8,'one to eight layers required')
    data = []
    for field in fields:
        require(type(field) is dict and set(field)=={'box','feather','pivot','move','degrees','zoom','wave','cycles'},
                'invalid field')
        for name,n in [('box',4),('pivot',2),('move',2)]:
            require(type(field[name]) is list and len(field[name])==n,'field shape')
        l,t,r,b = field['box']
        px,py = field['pivot']
        u,v = field['move']
        require(all(integer(x,0,w) for x in (l,r,px)) and all(integer(y,0,h) for y in (t,b,py))
                and l<r and t<b and integer(field['feather'],8,384)
                and integer(field['cycles'],0,3) and field['cycles']*4<job['frames'],
                'invalid bounds or undersampled layer')
        values = [u,v,field['degrees'],field['zoom'],field['wave']]
        require(all(type(x) in (float,int) and -m<=x<=m for x,m in zip(values,[96,96,30,20,16])),
                'field exceeds motion limits')
        data.append([l,t,r,b,field['feather'],px,py,*values,field['cycles']])
    require(any(any(row[7:12]) for row in data),'all layers are locked')
    return data


def mapping(nex,tmp,w,h,t):
    out = subprocess.check_output([str(nex.resolve()),'run',str(HERE/'layers.nex'),
                                   str(w),str(h),str(t)],cwd=tmp,timeout=60)
    flow,alpha = out.splitlines()
    f = vector(flow,w*h//32).reshape(h//8,w//8,2).astype('<f4')
    mask = vector(alpha,w*h//64).reshape(1,h//8,w//8,1).astype('<f4')
    require(mask.min()>=0 and mask.max()<=1,'invalid refinement mask')
    # Check both triangles of each grid cell before clamping at the image rim.
    dx = np.diff(f,axis=1)
    dy = np.diff(f,axis=0)
    def det(u,v):
        return (1+u[:,:,0])*(1+v[:,:,1])-u[:,:,1]*v[:,:,0]
    low = min(det(dx[:-1],dy[:,:-1]).min(),det(dx[1:],dy[:,1:]).min())
    require(low>0,'folded layer field, reduce displacement or widen feather')
    y,x = np.indices(f.shape[:2],dtype='f')
    u,v = x+f[:,:,0],y+f[:,:,1]
    proof = dict(phase=t,minimum_area=float(low),outside=int(np.sum(
        (u<0)|(v<0)|(u>x.max())|(v>y.max()))),active=int((mask>0).sum()),
        sha256=hashlib.sha256(f.tobytes()+mask.tobytes()).hexdigest())
    return f,mask,proof


def cubic(src,flow):
    """Separable Catmull-Rom, constant extension. Sample the clean anchor once."""
    h,w = src.shape[:2]
    y,x = np.indices((h,w),dtype='f')
    def kernel(p,limit):
        p = np.clip(p,0,limit-1)
        i = p.astype('i')
        t = (p-i).astype('f')
        weights = [-.5*t*(1-t)**2,1+t*t*(1.5*t-2.5),.5*t*(1+t*(4-3*t)),.5*t*t*(t-1)]
        return [(np.clip(i+k-1,0,limit-1),a[...,None]) for k,a in enumerate(weights)]
    cols = kernel(x+flow[:,:,0],w)
    return sum(wy*sum(wx*src[j,i] for i,wx in cols) for j,wy in kernel(y+flow[:,:,1],h))


class Layers:
    def __init__(self,a,tmp,job,track):
        (tmp/'fields.json').write_text(json.dumps(rows(job),allow_nan=False))
        self.maps = [mapping(a.nex,tmp,a.width,a.height,t) for t in track]
        self.proofs = [m[2] for m in self.maps]
        require(any(p['active'] for p in self.proofs),'no active latent cells')
        self.frames = iter(self.maps[1:])

    def __call__(self,sampler,a,tmp,spec,t):
        flow,mask,proof = next(self.frames)
        require(proof['phase']==t,'layer clock mismatch')
        src = np.fromfile(tmp/'anchor.f32',dtype='<f4').reshape(sampler.shape)[0]
        return cubic(src,flow)[None],mask,flow
