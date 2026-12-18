"""NEX latent joint preparation followed by independent SD refinement."""
import math
import subprocess
import time

import numpy as np
from render import HERE, vector
from worker import integer, require


def validate(job):
    joint = job['joint']
    require(type(joint) is dict and set(joint)-{'features'}=={'pivot','degrees','reach','restart'},
            'joint parameters')
    require(type(joint.get('features',0)) in (int,float) and 0<=joint.get('features',0)<=.9,
            'invalid decoder feature strength')
    p = joint['pivot']
    require(type(p) is list and len(p)==2 and integer(p[0],0,job['width']-1)
            and integer(p[1],0,job['height']-1),'joint pivot')
    require(integer(joint['reach'],32,768) and type(joint['degrees']) in (float,int)
            and 0<abs(joint['degrees'])<=25, 'joint limits')
    require(integer(joint['restart'],math.ceil(job['steps']*.55),job['steps']-2)
            and job['share']==0 and 'memory' not in job,'joint uses a late independent restart')


def project(sampler,a,tmp,joint,t):
    params = [a.width,a.height,*joint['pivot'],joint['reach'],joint['degrees']*t]
    raw = subprocess.check_output([str(a.nex),'run',str(HERE/'joint.nex'),*map(str,params)],
                                  cwd=tmp,timeout=60)
    data,mask,flow = raw.splitlines()
    return (vector(data,sampler.n).reshape(sampler.shape).astype('<f4'),
            vector(mask,sampler.n//4).reshape(*sampler.shape[:3],1).astype('<f4'),
            vector(flow,sampler.n//2).reshape(*sampler.shape[1:3],2).astype('<f4'))


def render(sampler,a,host,tmp,track,joint,features,projector=project):
    frames,timings = [],[]
    for i,u in enumerate(track):
        begin = time.monotonic()
        start = joint['restart'] if i else 0
        x = sampler.noise*float(sampler.grid[start])
        if i:
            target,mask,flow = projector(sampler,a,tmp,joint,u)
            features.maps.append((flow,mask[0]))
            x = x+target
        prev = np.zeros_like(x)
        for k in range(start,a.steps):
            z = x/math.hypot(1,sampler.grid[k])
            eps = host.predict(z,i,float(sampler.times[k]))
            if start and k==start:
                # Reset the multistep history at a local restart.
                _,prev = sampler.step(k,x,eps,prev)
            x,prev = sampler.step(k,x,eps,prev)
            if i:
                # Keep the surrounding latent at its prescribed noise level.
                # Give the model room to refine inside the joint, while
                # retaining some of the source detail near the clean endpoint.
                keep = target+float(sampler.grid[k+1])*sampler.noise
                weight = mask*(1-.48*(k-start+1)/(a.steps-start))
                x = keep+weight*(x-keep)
                prev = target+weight*(prev-target)
        if i==0:
            x.astype('<f4').tofile(tmp/'anchor.f32')
        frames.append((x,prev))
        timings.append(time.monotonic()-begin)
        print(f'frame {i}, {a.steps-start} evaluations, {timings[-1]:.2f}s',flush=True)
    return frames,timings


def interpolate(field,u,v):
    """Bilinear samples on an HWC feature plane, clamped at its perimeter."""
    h,w = field.shape[:2]
    u,v = np.clip(u,0,w-1),np.clip(v,0,h-1)
    x,y = u.astype(int),v.astype(int)
    r,b = np.minimum(x+1,w-1),np.minimum(y+1,h-1)
    fx,fy = (u-x)[...,None].astype('f'),(v-y)[...,None].astype('f')
    top = field[y,x]*(1-fx)+field[y,r]*fx
    bottom = field[b,x]*(1-fx)+field[b,r]*fx
    return top*(1-fy)+bottom*fy


class FeatureGuide:
    """Reuse intermediate decoder activations. Never read an output image."""
    def __init__(self,weight,metal):
        self.weight,self.metal = weight,metal
        self.anchor = None
        self.maps = []
        self.index = 0

    def mix(self,field):
        if self.anchor is None:
            self.anchor = field.copy()
            return field
        flow,mask = self.maps[self.index]
        self.index += 1
        h,w = field.shape[:2]
        require(flow.shape==(h//4,w//4,2) and field.shape==self.anchor.shape,'feature size')
        y,x = np.indices((h,w),dtype='f')
        u,v = (x+.5)/4-.5,(y+.5)/4-.5
        offsets = 4*interpolate(flow,u,v)
        source = interpolate(self.anchor,x+offsets[:,:,0],y+offsets[:,:,1])
        alpha = self.weight*interpolate(mask,u,v)
        return field*(1-alpha)+source*alpha

    def adapt(self,parent):
        guide = self
        class GuidedDecoder(parent):
            def conv(self,x,key,stride=1):
                # TAESD layer 17 immediately follows a 2x nearest repeat.
                # Mix its half-resolution feature map before final refinement.
                if key=='17':
                    if guide.metal:
                        import mlx.core as mx
                        src=np.asarray(x[0,::2,::2,:]).astype('f')
                        mixed=mx.array(guide.mix(src)).astype(x.dtype)[None]
                        x=mx.repeat(mx.repeat(mixed,2,axis=1),2,axis=2)
                    else:
                        import torch
                        src=x[0,:,::2,::2].permute(1,2,0).cpu().numpy()
                        mixed=torch.from_numpy(guide.mix(src)).to(x).permute(2,0,1)[None]
                        x=mixed.repeat_interleave(2,dim=2).repeat_interleave(2,dim=3)
                return super().conv(x,key,stride)
        return GuidedDecoder
