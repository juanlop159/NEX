"""Coordinate smile dynamics in NEX, anchored to the same 512-pixel face throughout."""
import json
import os
import subprocess

import numpy as np

from flow import sample
from parallax import numbers
from render import HERE,vector
from worker import integer,parse_job,require


def specification(path,shot):
    require(path.stat().st_size<=2048,'oversized expression')
    def unique(items):
        require(len(items)==len(dict(items)),'duplicate key')
        return dict(items)
    s = json.loads(path.read_bytes(),object_pairs_hook=unique)
    require(type(s) is dict and set(s)=={'lips','ticks','lift','spread','steps','prompt','negative'},
            'unexpected expression fields')
    require(numbers(s['lips'],[(40,472),(40,472),(24,104)]),'mouth position or radius')
    x,y,r = s['lips']
    require(1.35*r<=min(x,512-x) and r<=min(y,512-y),'mouth outside support')
    ticks = s['ticks']
    n = shot['fps']*shot['seconds']
    require(type(ticks) is list and len(ticks)==4 and all(integer(v,0,n) for v in ticks)
            and shot['fps']>=8,'invalid expression clock')
    a,b,c,d = ticks
    require(b-a>=4 and c>=b and d-c>=4 and d-a<=72 and (d-a)%2==0,'invalid envelope')
    require(numbers([s['lift'],s['spread']],[(0,.32),(0,.21)]) and s['lift']>0,'corner motion')
    require(integer(s['steps'],2,min(5,shot['subject']['steps']//2)),'late steps')
    job = parse_job(dict(shot['subject'],prompt=s['prompt'],negative=s['negative']))
    return s,job


def trajectory(nex,shot,s):
    count = shot['seconds']*shot['fps']+1
    args = [count,shot['fps'],*s['ticks'],s['lift'],s['spread']]
    lines = subprocess.check_output([str(nex.resolve()),'run',str(HERE/'expression.nex'),*map(str,args)],
            env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=30).splitlines()
    require(len(lines)==count+1,'incomplete NEX expression')
    field = vector(lines[0],41*33*5).reshape(33,41,5).astype('f')
    controls = np.stack([vector(line,3) for line in lines[1:]]).astype('f')
    require(controls.min()>=0 and controls.max()<=1,'invalid activation')
    return field,controls


def area(flow):
    dx,dy = np.diff(flow,axis=1),np.diff(flow,axis=0)
    def det(u,v):
        return float(((1+u[...,0])*(1+v[...,1])-u[...,1]*v[...,0]).min())
    return min(det(dx[:-1],dy[:,:-1]),det(dx[1:],dy[:,1:]))


class Performance:
    def __init__(self,seq,nex,s):
        self.seq,self.spec = seq,s
        self.field,self.controls = trajectory(nex,seq.spec,s)
        self.active = [k for k,v in enumerate(self.controls) if v.any()]
        a,_,_,d = s['ticks']
        self.keys = list(range(a+2,d,2))
        require(self.active==list(range(a+1,d)),'bad activation interval')
        y,x = np.indices((64,64),dtype='f')*8+4
        self.maps = {}
        self.minimum = 1.
        self.peak = 0.
        for k in self.active:
            base,_,_ = seq.maps[k]
            u,v = x+8*base[...,0],y+8*base[...,1]
            offset,mask = self.deform(u,v,k)
            target = base+offset/8
            support = (mask>0)&(x>=32)&(x<480)&(y>=32)&(y<480)
            xy = np.stack([u,v],axis=-1)+offset
            det = area(target)
            require(det>.15 and support.any() and xy[support].min()>=4 and xy[support].max()<=508,
                    f'expression support or fold at tick {k}')
            self.minimum = min(det,self.minimum)
            self.peak = max(self.peak,float(np.max(np.linalg.norm(offset,axis=-1))))
            self.maps[k] = target,mask[...,None]

    def deform(self,x,y,k):
        cx,cy,r = self.spec['lips']
        f = sample(self.field,20+(x-cx)*10/r,16+(y-cy)*10/r)
        left,right,cheek = self.controls[k]
        weight = left+(right-left)*f[...,3]
        delta = np.stack((weight*f[...,0],weight*f[...,1]+cheek*f[...,2]),-1)*r
        return delta,f[...,4]*np.maximum(weight,cheek)
