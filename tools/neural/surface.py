"""Local 3D feature control and visibility-gated, one-frame neural memory."""
import hashlib
import math
import subprocess
import time

import numpy as np

from articulation import FeatureGuide, interpolate
from head_turn import displacement, limit_stretch, project, resample
from render import HERE, vector
from worker import require


def validate(job):
    s = job['surface']
    require('head' in job and job['head'].get('single') is True,'fixed-pivot head required')
    require(type(s) is dict and set(s)=={'history','relief'},'surface fields')
    for key,limit in (('history',.5),('relief',1)):
        require(type(s[key]) in (int,float) and 0<=s[key]<=limit,'invalid '+key)
    a,b = (job['head'][k][3] for k in ('start','finish'))
    require(25<=abs(a)<=60 and a*b>0 and abs(a)<abs(b),'expected outward turn')
    require(job['head']['features']>0,'surface requires decoder features')


def rig(a,tmp,head,yaw,strength,base):
    args = [a.width,a.height,*head['start'],yaw,strength]
    base.astype('<f4').tofile(tmp/'baseflow.f32')
    result = subprocess.check_output([str(a.nex),'run',str(HERE/'surface.nex'),*map(str,args)],
                                     cwd=tmp,timeout=60)
    field = vector(result.strip(),5*a.width*a.height//16).reshape(*base.shape[:2],5).astype('f')
    for row in field:
        delta = row[:,0].copy()
        row[:,0] = (limit_stretch(delta)-limit_stretch(-delta[::-1])[::-1])/2
    return field,hashlib.sha256(result).hexdigest()


def previous_map(previous,current):
    """Invert the previous monotonic row map in common source coordinates."""
    h,w = current.shape[:2]
    y,x = np.indices((h,w),dtype='f')
    u = np.empty_like(x)
    for j in range(h):
        old = x[j]+previous[j,:,0]/4
        require(np.all(np.diff(old)>0),'folded correspondence')
        u[j] = np.interp(x[j]+current[j,:,0]/4,old,x[j])
    visible = interpolate(previous[:,:,2:3],u,y)[:,:,0]
    return np.stack(((u-x)*4,visible*current[:,:,2]),axis=2)


def cubic(field,x):
    """Horizontal four-tap Hermite interpolation of an HWC activation grid."""
    x = np.clip(x,0,field.shape[1]-1)
    i = x.astype(int)
    t = (x-i).astype('f')[...,None]
    y = np.arange(x.shape[0])[:,None]
    a,b,c,d = (field[y,np.clip(i+k,0,field.shape[1]-1)] for k in (-1,0,1,2))
    value = b+.5*t*((c-a)+t*((2*a-5*b+4*c-d)+t*(3*(b-c)+d-a)))
    return np.clip(value,np.minimum(b,c),np.maximum(b,c))


class SurfaceGuide(FeatureGuide):
    anchor_count = 1

    def mix(self,field):
        if self.anchor is None:
            self.anchor = field.copy()
            self.last = field.copy()
            return field
        flow,link,history = self.maps[self.index]
        self.index += 1
        y,x = np.indices(field.shape[:2],dtype='f')
        data = interpolate(flow,(x+.5)/2-.5,(y+.5)/2-.5)
        anchor = cubic(self.anchor,x+data[:,:,0]/2)
        mask = data[:,:,1:]
        # A new occlusion must clear the prior even if the preceding
        # frame has strong evidence at the same screen position.
        previous,shared = resample(self.last,link,2)
        source = anchor+history*shared*(previous-anchor)
        confidence = mask[:,:,1:2]
        local = mask[:,:,2:3]
        alpha = self.weight*confidence+(1-self.weight)*local*.8
        result = field+alpha*(source-field)
        # Keep raw features only, never accumulate recursively mixed detail.
        self.last = field.copy()
        return result


def sequence(sampler,a,host,tmp,track,job,guide):
    head,s = job['head'],job['surface']
    states,timings,proofs = [],[],[]
    for i,t in enumerate(track):
        begin = time.monotonic()
        grid,proof = project(a,tmp,head,t)
        if i==0:
            origin = grid
        base = displacement(origin,grid,head)
        if not i:
            base[:,:,0] = 0
        flow,proof['surface_sha256'] = rig(a,tmp,head,proof['yaw'],s['relief'],base)
        proofs.append(proof)
        start = head['restart'] if i else 0
        x = sampler.noise*float(sampler.grid[start])
        if i:
            link = previous_map(last,flow)
            guide.maps.append((flow,link,s['history']))
            anchor,mask = resample(states[0][0][0],flow,8)
            # A discontinuity at the nose can still sample the disappearing
            # eye after resampling to 1/8 resolution. Use the adjacent cheek
            # as a low-frequency prior there and let the U-Net refine it.
            y,xpos = np.indices(anchor.shape[:2],dtype='f')
            cover = mask[:,:,3:4]
            data = interpolate(flow,(xpos+.5)*2-.5,(y+.5)*2-.5)
            cheek = interpolate(states[0][0][0],xpos+data[:,:,0]/8,y+.33*head['start'][2]/8)
            anchor = anchor+cover*(cheek-anchor)
            prior,shared = resample(states[-1][0][0],link,8)
            target = (anchor+s['history']*shared*(prior-anchor))[None]
            x = x+target
            weight = mask[None,:,:,0:1]-.36*mask[None,:,:,1:2]
        prev = np.zeros_like(x)
        for k in range(start,a.steps):
            z = x/math.hypot(1,sampler.grid[k])
            eps = host.predict(z,i,float(sampler.times[k]))
            if start and k==start:
                _,prev = sampler.step(k,x,eps,prev)
            x,prev = sampler.step(k,x,eps,prev)
            if start:
                keep = target+float(sampler.grid[k+1])*sampler.noise
                x = keep+weight*(x-keep)
                prev = target+weight*(prev-target)
        last = flow
        states.append((x,prev))
        timings.append(time.monotonic()-begin)
        print(f'frame {i}, {a.steps-start} evaluations, {timings[i]:.2f}s',flush=True)
    return states,timings,proofs
