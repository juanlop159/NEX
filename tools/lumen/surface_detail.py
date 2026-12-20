"""Recover multi-view surface detail from the actor's own performance."""
import json
import subprocess

import cv2
import numpy as np

from chart import HERE, full, require, smooth
from continuity import ENV, vector
from eyelid import local
from light import blur, gray, sample, support


def poses(nex,tmp,rows,role,mode='run'):
    schedule=rows[:,[0,1,11,14]]
    (tmp/'poses.json').write_text(json.dumps([schedule.tolist(),role],allow_nan=False))
    data=subprocess.check_output([nex.resolve(),mode,HERE/'baseline.nex'],cwd=tmp,env=ENV,timeout=30)
    ticks=np.asarray(vector(data.strip(),7))
    require(np.isfinite(ticks).all() and np.all(ticks==np.floor(ticks)) and
            np.all((ticks>=0)&(ticks<len(rows))) and len(set(ticks))==7,'invalid view keys')
    return ticks.astype(int).tolist()


def footprint(x,y):
    # Singular values of the map from sensor pixels to neutral texels.
    # A shear may preserve area while making one axis unreliable.
    uy,ux=np.gradient(x)
    vy,vx=np.gradient(y)
    det=ux*vy-uy*vx
    a=np.hypot(ux+vy,uy-vx)
    b=np.hypot(ux-vy,uy+vx)
    return det,.5*(a+b),.5*np.abs(a-b)


def region(field,rig):
    u,v,x,y=field[...,:4].transpose(2,0,1)
    hold,*_=support(field,rig)
    # Exclude the full swept eyelid and the jaw/neck transition.
    for eye in rig['eyes']:
        q,b=local(field,eye)
        hold*=smooth((np.maximum(np.abs(q)/1.26,np.abs(b)/2.9)-1)/.30)
    ly=rig['mouth'][1]
    left,right=np.array(rig['eyes'])[:,:2]
    d=np.linalg.norm(right-left)
    hold*=smooth(((ly-y)/d+.07)/.25)
    det,major,minor=footprint(x,y)
    stable=smooth((minor-.22)/.40)*smooth((2.5-major)/1.12)*(det>0)
    keep=hold*stable*smooth((np.minimum(np.minimum(x,y),512-np.maximum(x,y))-1)/6)
    return np.clip(keep,0,1)


def deposit(nex,tmp,signal,chart,mode='run'):
    h,w=signal.shape
    require(chart.shape==(h,w,3) and h*w<=349525,'invalid material samples')
    values=np.stack([signal,signal*signal,np.ones_like(signal)],-1)
    values.astype('<f4').tofile(tmp/'moments.f32')
    chart.astype('<f4').tofile(tmp/'chart.f32')
    subprocess.run([nex.resolve(),mode,HERE/'deposit.nex',str(w),str(h)],
                   check=True,cwd=tmp,env=ENV,timeout=45)
    data=np.fromfile(tmp/'deposit.f32','<f4').reshape(512,512,3)
    require(np.isfinite(data).all() and data[...,2].min()>=0,'invalid accumulated material')
    return data


def band(moment):
    # Filter after registration. A pixel-sized kernel in the image would
    # represent a different patch of skin each time the face turns.
    total,_,mass=moment.transpose(2,0,1)
    def normalized(radius):
        return blur(total,radius)/np.maximum(blur(mass,radius),1.e-4)
    value=np.clip(normalized(.60)-normalized(3.5),-.12,.12)
    weight=smooth((blur(mass,2)-.08)/.5)*smooth((mass-.05)/.5)
    return np.stack([value,value*value,np.ones_like(value)],-1)*weight[...,None]


def response(nex,tmp,w,h,task,shape,mode):
    require(mode in ('run','interpret') and task in (0,1,2),'invalid band task')
    subprocess.run([nex.resolve(),mode,HERE/'band.nex',str(w),str(h),str(task)],
                   check=True,cwd=tmp,env=ENV,timeout=45)
    result=np.fromfile(tmp/'response.f32','<f4').reshape(shape)
    require(np.isfinite(result).all(),'invalid filtered material')
    return result


def observe(nex,tmp,rgb,coords,mode='run',trace=False):
    h,w,c=rgb.shape
    require(c==3 and coords.shape==rgb.shape and h*w<=349525,'invalid material chart')
    rgb.astype('<f4').tofile(tmp/'light.f32')
    coords.astype('<f4').tofile(tmp/'chart.f32')
    return response(nex,tmp,w,h,2 if trace else 1,(512,512,3),mode)


def energy(nex,tmp,plane,mode='run'):
    h,w=plane.shape
    plane.astype('<f4').tofile(tmp/'energy.f32')
    return response(nex,tmp,w,h,0,plane.shape,mode)


class Detail:
    def __init__(self,nex,tmp,chart,rows,load):
        self.nex,self.tmp,self.chart,self.rows=nex,tmp,chart,rows
        self.views=poses(nex,tmp,rows,chart.role)
        total=np.zeros((512,512,3),'f')
        front=np.zeros_like(total)
        hits=np.zeros(total.shape[:2],'f')
        for k in self.views:
            require(rows[k,0]==chart.role and rows[k,11]<=.04,'invalid source pose')
            field=full(chart.sample(rows[k]))
            mask=region(field,chart.rig)
            coords=np.dstack((field[...,2:4],mask))
            moment=observe(nex,tmp,load(k),coords)
            # Each view has at most one vote, regardless of magnification.
            total+=moment
            front+=moment/(1+(rows[k,1]/10)**2)
            hits+=(moment[...,2]>.20)
        first,second,mass=total.transpose(2,0,1)
        mean=first/np.maximum(mass,.01)
        scatter=np.sqrt(np.maximum(second/np.maximum(mass,.01)-mean**2,0))
        # Invisible texels and disagreement between views suppress relief.
        trust=smooth((mass-1.3)/2.9)*smooth((hits-1)/2)*(1-smooth((scatter-.018)/.033))
        self.covered=int((trust>.5).sum())
        require(self.covered>128,'insufficient multi-view coverage')
        # A softer area benefits from the less foreshortened observations.
        # Strong markings instead keep the consensus of all seven angles.
        frontal=front[...,0]/np.maximum(front[...,2],.01)
        strong=smooth((np.sqrt(energy(nex,tmp,mean*mean))-.008)/.018)
        target=(1-strong)*1.01*frontal+strong*.70*mean
        current=(1-strong)*.95+strong*.70
        self.atlas=np.stack([target,current,trust],-1).astype('<f4')
        self.atlas.tofile(tmp/'surface.f32')

    def frame(self,k,rgb):
        row=self.rows[k]
        require(row[0]==self.chart.role,'wrong actor')
        amount=float(smooth((abs(row[1])-5)/17))
        if not amount:
            return rgb,0
        field=full(self.chart.sample(row))
        mask=region(field,self.chart.rig)
        x,y,w,h=cv2.boundingRect((mask>0).astype('uint8'))
        require(w*h>0,'empty detail footprint')
        # Include the neighbours needed to differentiate the chart at
        # the bounding box. They have zero coverage.
        win=np.s_[max(0,y-1):y+h+1,max(0,x-1):x+w+1]
        coords=np.dstack((field[win][...,2:4],mask[win]))
        raw=rgb[win].astype('f')
        # Subtract detail already present under this frame's illumination.
        # Leave the broad lighting and the chroma of the original in place.
        now=observe(self.nex,self.tmp,raw,coords)
        goal,current,trust=self.atlas.transpose(2,0,1)
        delta=(goal*now[...,2]-current*now[...,0])*trust
        np.repeat(delta[...,None],3,axis=2).astype('<f4').tofile(self.tmp/'surface.f32')
        shade=sample(self.nex,self.tmp,np.zeros_like(raw),coords)[...,0]
        change=.051*np.tanh(shade.astype('d')/.051)*amount*(1-.41*field[win][...,6])
        r,g,b=raw.astype('d').transpose(2,0,1)
        value=(299*r+587*g+114*b)/1000
        lift=np.expm1(change)*(value+32)
        out=rgb.copy()
        out[win]=np.clip(np.rint(raw+lift[...,None]),0,255).astype('uint8')
        changed=(out!=rgb).any(-1)
        require(not (changed&(mask<=0)).any(),'leaked outside skin')
        return out,int(changed.sum())
