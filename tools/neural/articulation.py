"""NEX latent joint preparation followed by independent SD refinement."""
import math
import subprocess
import time

import numpy as np
from render import HERE, vector
from worker import integer, require


def validate(job):
    joint = job['joint']
    require(type(joint) is dict and set(joint)=={'pivot','degrees','reach','restart'},
            'joint parameters')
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
    data,mask = raw.splitlines()
    return (vector(data,sampler.n).reshape(sampler.shape).astype('<f4'),
            vector(mask,sampler.n//4).reshape(*sampler.shape[:3],1).astype('<f4'))


def render(sampler,a,host,tmp,track,joint):
    frames,timings = [],[]
    for i,u in enumerate(track):
        begin = time.monotonic()
        start = joint['restart'] if i else 0
        x = sampler.noise*float(sampler.grid[start])
        if i:
            target,mask = project(sampler,a,tmp,joint,u)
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
