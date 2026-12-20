"""Recover multi-view surface detail from the actor's own performance."""
import json
import subprocess

import cv2
import numpy as np

from chart import HERE, full, require, smooth
from continuity import ENV, vector
from eyelid import local
from light import blur, gray, sample, support
from night import lamps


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


def contrast(rgb):
    # Separate surface markings from changes in exposure and gross shading.
    log=np.log(32.+gray(rgb.astype('f')))
    return .085*np.tanh((blur(log,.50)-blur(log,3.8))/.085)


class Detail:
    def __init__(self,nex,tmp,chart,rows,load):
        self.nex,self.tmp,self.chart,self.rows=nex,tmp,chart,rows
        self.views=poses(nex,tmp,rows,chart.role)
        self.light=lamps(nex,tmp,rows)
        total=np.zeros((512,512,3),'f')
        hits=np.zeros(total.shape[:2],'f')
        for k in self.views:
            require(rows[k,0]==chart.role and rows[k,11]<=.04,'invalid source pose')
            field=full(chart.sample(rows[k]))
            mask=region(field,chart.rig)
            coords=np.dstack((field[...,2:4],mask))
            moment=deposit(nex,tmp,contrast(load(k)),coords)
            # Do not let magnified observations win by producing more samples.
            total+=moment/np.maximum(1.,moment[...,2:])
            hits+=(moment[...,2]>.20)
        first,second,mass=total.transpose(2,0,1)
        mean=first/np.maximum(mass,.01)
        scatter=np.sqrt(np.maximum(second/np.maximum(mass,.01)-mean**2,0))
        # Invisible texels and disagreement between views suppress relief.
        trust=smooth((mass-1.3)/2.9)*smooth((hits-1)/2)*(1-smooth((scatter-.018)/.033))
        self.covered=int((trust>.5).sum())
        require(self.covered>128,'insufficient multi-view coverage')
        height=mean-blur(mean,3.6)
        # A second pass should not keep deepening freckles or creases.
        # Measure contrast in material coordinates so the gain doesn't
        # oscillate with focus or contrast changes in individual frames.
        rms=np.sqrt(blur(height*height,7))
        strength=.18+.70*(1-smooth((rms-.008)/.022))
        dy,dx=np.gradient(blur(height,.66))
        texture=np.stack([height,dx,dy],-1)*(trust*strength)[...,None]
        texture.astype('<f4').tofile(tmp/'surface.f32')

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
        win=np.s_[y:y+h,x:x+w]
        coords=np.dstack((field[win][...,2:4],mask[win]))
        raw=rgb[win].astype('f')
        relief=sample(self.nex,self.tmp,np.zeros_like(raw),coords)
        height,dx,dy=relief.transpose(2,0,1)
        # Treat the consistent log-contrast band as shallow relief, not
        # measured depth. Direction comes from the two current area lights.
        light=self.light[k]
        lx,ly=(light[:,:2]*light[:,3:4]).sum(0)
        shade=height-.57*(lx*dx+ly*dy)
        change=.071*np.tanh(shade/.062)*amount*(1-.41*field[win][...,6])
        value=gray(raw)
        lift=np.expm1(change)*(value+32)
        out=rgb.copy()
        out[win]=np.clip(np.rint(raw+lift[...,None]),0,255).astype('uint8')
        changed=(out!=rgb).any(-1)
        require(not (changed&(mask<=0)).any(),'leaked outside skin')
        return out,int(changed.sum())
