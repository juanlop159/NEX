"""A projected, flexing finger in the moving wrist frame."""
import hashlib
import math
import subprocess

import numpy as np
from articulation import interpolate, project
from render import HERE, vector
from worker import integer, require


def validate(job,*,group=False):
    d = job['digit']
    require('joint' in job and job['joint'].get('features',0)>0 and type(d) is dict and
            set(d)=={'name','points','bend','spread','radius'}, 'digit needs a guided wrist')
    names = ('T','I','M','R','P') if group else ('I','M','R','P')
    require(d['name'] in names and integer(d['spread'],-14,14)
            and integer(d['radius'],5,24),'invalid finger control')
    bend = d['bend']
    require(type(bend) is list and len(bend)==3 and all(integer(x,0,50) for x in bend)
            and 0<sum(bend)<=70,'invalid relative flexion')
    pts,j = d['points'],job['joint']
    require(type(pts) is list and len(pts)==4 and
            all(type(p) is list and len(p)==2 and integer(p[0],0,job['width']-1) and
                integer(p[1],0,job['height']-1) and p[1]<=j['pivot'][1] and
                math.dist(p,j['pivot'])<=j['reach']-48 for p in pts),'outside rigid wrist')
    require(all(5<=math.dist(p,q)<=128 for p,q in zip(pts,pts[1:])) and
            math.dist(pts[0],pts[-1])>=.92*sum(math.dist(p,q) for p,q in zip(pts,pts[1:])),
            'start from an extended finger')


def skeleton(nex,tmp,d,t):
    args = [t,d['spread'],*sum(d['points'],[]),*d['bend']]
    raw = subprocess.check_output([str(nex),'run',str(HERE/'digit.nex'),*map(str,args)],
                                  cwd=tmp,timeout=60)
    xyz = vector(raw.strip(),12).reshape(4,3)
    return xyz,dict(xyz=xyz.tolist(),sha256=hashlib.sha256(raw).hexdigest())


def inverse(xy,source,target,radius):
    """Nearest projected bone with a smooth capsule skirt around its swept area."""
    best = np.full(xy.shape[:-1],np.inf)
    shift = np.zeros_like(xy)
    for j in range(3):
        a,b = target[j:j+2]
        axis = b-a
        s = np.clip(((xy-a)@axis)/(axis@axis),0,1)[...,None]
        dst = a+s*axis
        src = source[j]+s*(source[j+1]-source[j])
        dist = np.linalg.norm(xy-dst,axis=-1)
        closer = dist<best
        shift[closer] = (src-dst)[closer]
        best = np.minimum(best,dist)
    # Fade over a longer distance behind the tip so the old outline clears.
    travel = np.linalg.norm(shift,axis=-1)
    u = np.clip((best-radius)/(1.5*radius+travel),0,1)
    return shift*(1-u*u*(3-2*u))[...,None]


class Finger:
    def __init__(self,a,tmp,job):
        self.d = job['digit']
        self.source = np.array(self.d['points'],dtype='f')
        _,first = skeleton(a.nex,tmp,self.d,0)
        self.proofs = [first]

    def __call__(self,sampler,a,tmp,joint,t):
        base,mask,flow = project(sampler,a,tmp,joint,t)
        xyz,proof = skeleton(a.nex,tmp,self.d,t)
        self.proofs.append(proof)
        y,x = np.indices(flow.shape[:2],dtype='f')
        xy = 8*(np.stack((x,y),axis=2)+flow+.5)
        offset = inverse(xy,self.source,xyz[:,:2].astype('f'),self.d['radius']).astype('f')/8
        flow += offset
        anchor = np.fromfile(tmp/'anchor.f32',dtype='<f4').reshape(base.shape)
        sample = interpolate(anchor[0],x+flow[:,:,0],y+flow[:,:,1])
        # Preserve the original cubic wrist sampler outside the moving digit.
        alpha = np.minimum(1,np.linalg.norm(offset,axis=2,keepdims=True)*4)
        return base+alpha*(sample-base),mask,flow
