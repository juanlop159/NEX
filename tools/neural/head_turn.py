"""Two generated views, an occlusion-aware NEX head, independent solver restarts."""
import hashlib
import math
import subprocess
import time

import numpy as np

from articulation import FeatureGuide, interpolate
from render import HERE, vector
from worker import integer, require


def validate(job):
    head = job['head']
    require(type(head) is dict and set(head)-{'single'}=={'start','finish','restart','features'},
            'head parameters')
    require(type(head.get('single',False)) is bool,'invalid head source mode')
    require(not {'joint','memory'}.intersection(job) and job['share']==0 and job['frames']>=3,
            'head requires an independent sequence of at least three frames')
    for name in ('start','finish'):
        p = head[name]
        require(type(p) is list and len(p)==4 and integer(p[0],0,job['width']-1)
                and integer(p[1],0,job['height']-1) and integer(p[2],24,192)
                and integer(p[3],-90,90),'invalid head calibration')
    if head.get('single'):
        require(head['start'][:3]==head['finish'][:3],'single anchor requires a fixed pivot and scale')
    require(0<abs(head['start'][3]-head['finish'][3])<=90,'invalid head arc')
    require(integer(head['restart'],math.ceil(job['steps']*.40),job['steps']-2),
            'invalid head restart')
    require(type(head['features']) in (float,int) and 0<=head['features']<=.9,
            'invalid feature strength')


def project(a,tmp,head,t):
    args = [a.width,a.height,t,*head['start'],*head['finish']]
    raw = subprocess.check_output([str(a.nex),'run',str(HERE/'head.nex'),*map(str,args)],
                                  cwd=tmp,timeout=60)
    rows = [vector(line,7*a.width//4) for line in raw.splitlines()]
    require(len(rows)==a.height//4,'bad head projection')
    grid = np.asarray(rows,dtype='f').reshape(a.height//4,a.width//4,7)
    inside = grid[:,:,6]>0
    require(inside.any(),'empty head projection')
    for j in (0,1):
        x,y = grid[:,:,2*j:2*j+2].transpose(2,0,1)
        grid[:,:,4+j] *= (x>=0)&(x<a.width)&(y>=0)&(y<a.height)
    mask = grid[:,:,4]+2*grid[:,:,5]
    counts = [int(np.sum(inside&(mask==i))) for i in range(4)]
    return grid,dict(yaw=(1-t)*head['start'][3]+t*head['finish'][3],
                     map_sha256=hashlib.sha256(raw).hexdigest(),visibility=counts)


def transfer(anchors,grid,t,stride):
    """Sample HWC anchors at projected locations, without bleeding through hidden surfaces."""
    h,w,c = anchors[0].shape
    require(anchors[1].shape==(h,w,c) and grid.shape==(h*stride//4,w*stride//4,7),
            'inconsistent head projection')
    y,x = np.indices((h,w),dtype='f')
    u,v = (x+.5)*stride/4-.5,(y+.5)*stride/4-.5
    total = np.zeros((h,w,1),dtype='f')
    value = np.zeros((h,w,c),dtype='f')
    for j,weight in enumerate((1-t,t)):
        visible = grid[:,:,4+j:5+j]
        xy = grid[:,:,2*j:2*j+2]
        coverage = interpolate(visible,u,v)
        coords = interpolate(xy*visible,u,v)/np.maximum(coverage,1e-6)/stride-.5
        samples = interpolate(anchors[j],coords[:,:,0],coords[:,:,1])
        total += weight*coverage
        value += weight*coverage*samples
    return value/np.maximum(total,1e-6),total


class HeadGuide(FeatureGuide):
    anchor_count = 2

    def __init__(self,weight,metal):
        super().__init__(weight,metal)
        self.anchors = []

    def mix(self,field):
        if len(self.anchors)<2:
            self.anchors.append(field.copy())
            return field
        grid,t = self.maps[self.index]
        self.index += 1
        value,confidence = transfer(self.anchors,grid,t,2)
        return field+self.weight*confidence*(value-field)


def render(sampler,a,host,tmp,track,head,features):
    if head.get('single'):
        return single(sampler,a,host,tmp,track,head,features)
    history = []
    n = len(track)
    states,timings,proofs = [None]*n,[None]*n,[None]*n
    for i in [0,n-1,*range(1,n-1)]:
        begin = time.monotonic()
        t = track[i]
        start = 0 if i in (0,n-1) else head['restart']
        x = sampler.noise*float(sampler.grid[start])
        if start:
            grid,proofs[i] = project(a,tmp,head,t)
            features.maps.append((grid,t))
            # Both anchors started at the same noise. Their solver states
            # at the same sigma preserve that correlation across the shot.
            # Let the model redraw the silhouette and newly exposed parts.
            x,prev = [(1-t)*a0+t*a1 for a0,a1 in zip(*history)]
            anchors = [states[j][0][0] for j in (0,n-1)]
            target,confidence = transfer(anchors,grid,t,8)
            target = target[None]
            confidence = confidence[None]
        else:
            prev = np.zeros_like(x)
        for k in range(start,a.steps):
            if not start and k==head['restart']:
                history.append((x.copy(),prev.copy()))
            z = x/math.hypot(1,sampler.grid[k])
            eps = host.predict(z,i,float(sampler.times[k]))
            x,prev = sampler.step(k,x,eps,prev)
            if start and k<start+3:
                # Gradually release the interior. Leave late texture to SD.
                correction = .22*(1-(k-start)/3)*confidence*(target-prev)
                x = x+correction
                prev = prev+correction
        states[i] = (x,prev)
        timings[i] = time.monotonic()-begin
        print(f'frame {i}, {a.steps-start} evaluations, {timings[i]:.2f}s',flush=True)
    return states,timings,proofs


def limit_stretch(offsets):
    """Bound projected stretch. Preserve zero displacement outside support.

    At 4 px spacing the source coordinate must advance at least 2.6 px.
    Each side propagates the bound towards the displaced area. The last
    pass can only raise a sample to the preceding lower bound.
    """
    ramp = 1.4*np.arange(len(offsets))
    forward = np.maximum.accumulate(np.minimum(0,offsets)+ramp)-ramp
    back = np.minimum.accumulate((np.maximum(0,offsets)+ramp)[::-1])[::-1]-ramp
    return np.maximum.accumulate(ramp+back+forward)-ramp


def displacement(origin,grid,head):
    """Extend projected motion to the contour, then taper to the fixed background."""
    cx,cy,scale,start = head['start']
    direction = 1 if head['finish'][3]<start else -1
    h,w = grid.shape[:2]
    flow = np.zeros((h,w,3),dtype='f')
    x = np.arange(w,dtype='f')*4+2
    for j,row in enumerate(grid):
        region = np.flatnonzero(row[:,6])
        visible = np.flatnonzero(row[:,4])
        base = np.flatnonzero(origin[j,:,6])
        if not len(base) or not len(region):
            continue
        left,right = region[0],region[-1]
        # Keep the two silhouettes registered where an arc disappears
        # behind the nose. Never extend its hidden decoder features.
        margin = min(x[right]-x[left],.065*scale)
        interior = visible[(x[visible]>x[left]+margin)&(x[visible]<x[right]-margin)]
        points = np.r_[left,interior,right]
        sources = np.r_[x[base[0]],row[interior,0],x[base[-1]]]
        offsets = np.interp(x,x[points],sources-x[points])
        gap = np.maximum(0,np.maximum(x[left]-x,x-x[right]))
        mask = np.clip(1-gap/(.62*scale),0,1)*min(1,len(region)*4/scale)
        # Hair, neck and accessories do not follow the skull surface.
        # Limit deformation over the posterior cap and release its texture.
        v = (4*j+2-cy)/scale
        keep = np.clip((1.02-direction*(x-cx)/scale)/1.95,0,1)
        keep = keep*keep*(3-2*keep)
        vertical = np.clip(min((v+1.38)/.68,(1.60-v)/.38),0,1)
        mask *= keep*vertical
        forward = limit_stretch(offsets*mask)
        backward = -limit_stretch(-offsets[::-1]*mask[::-1])[::-1]
        flow[j,:,0] = (forward+backward)/2
        flow[j,:,1] = mask
        flow[j,:,2] = mask*row[:,4]
    return flow


def resample(field,flow,stride):
    h,w = field.shape[:2]
    y,x = np.indices((h,w),dtype='f')
    data = interpolate(flow,(x+.5)*stride/4-.5,(y+.5)*stride/4-.5)
    return interpolate(field,x+data[:,:,0]/stride,y),data[:,:,1:]


class SingleGuide(FeatureGuide):
    anchor_count = 1

    def mix(self,field):
        if self.anchor is None:
            self.anchor = field.copy()
            return field
        value,mask = resample(self.anchor,self.maps[self.index],2)
        self.index += 1
        return field+self.weight*mask[:,:,1:]*(value-field)


def single(sampler,a,host,tmp,track,head,features):
    states,timings,proofs = [],[],[]
    for i,t in enumerate(track):
        begin = time.monotonic()
        grid,proof = project(a,tmp,head,t)
        proofs.append(proof)
        start = head['restart'] if i else 0
        x = sampler.noise*float(sampler.grid[start])
        if not i:
            origin = grid
        else:
            flow = displacement(origin,grid,head)
            features.maps.append(flow)
            prior,mask = resample(states[0][0][0],flow,8)
            target = prior[None]
            x = x+target
        prev = np.zeros_like(x)
        for k in range(start,a.steps):
            z = x/math.hypot(1,sampler.grid[k])
            eps = host.predict(z,i,float(sampler.times[k]))
            if start and k==start:
                _,prev = sampler.step(k,x,eps,prev)
            x,prev = sampler.step(k,x,eps,prev)
            if start:
                keep = target+float(sampler.grid[k+1])*sampler.noise
                weight = mask[None,:,:,0:1]-.36*mask[None,:,:,1:2]
                x = keep+weight*(x-keep)
                prev = target+weight*(prev-target)
        states.append((x,prev))
        timings.append(time.monotonic()-begin)
        print(f'frame {i}, {a.steps-start} evaluations, {timings[i]:.2f}s',flush=True)
    return states,timings,proofs
