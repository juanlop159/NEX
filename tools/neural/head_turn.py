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
    require(type(head) is dict and set(head)=={'start','finish','restart','features'},
            'head parameters')
    require(not {'joint','memory'}.intersection(job) and job['share']==0 and job['frames']>=3,
            'head requires two anchors and at least one independent interior')
    for name in ('start','finish'):
        p = head[name]
        require(type(p) is list and len(p)==4 and integer(p[0],0,job['width']-1)
                and integer(p[1],0,job['height']-1) and integer(p[2],24,192)
                and integer(p[3],-90,90),'invalid head calibration')
    require(0<abs(head['start'][3]-head['finish'][3])<=90,'invalid head arc')
    require(integer(head['restart'],math.ceil(job['steps']*.55),job['steps']-2),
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
            anchors = [states[j][0][0] for j in (0,n-1)]
            value,confidence = transfer(anchors,grid,t,8)
            outside = (1-t)*anchors[0]+t*anchors[1]
            support = np.minimum(1,confidence*3)
            target = (outside+support*(value-outside))[None]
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
                weight = 1-.55*confidence[None]*(k-start+1)/(a.steps-start)
                x = keep+weight*(x-keep)
                prev = target+weight*(prev-target)
        states[i] = (x,prev)
        timings[i] = time.monotonic()-begin
        print(f'frame {i}, {a.steps-start} evaluations, {timings[i]:.2f}s',flush=True)
    return states,timings,proofs
