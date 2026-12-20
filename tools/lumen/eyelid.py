"""Reproject a blink from the same shot's head-local material keys."""
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from chart import HERE, full, require, smooth
from continuity import ENV, vector
from light import gray


def schedule(nex,rows,mode='run',*,lashes=False):
    require(mode in ('interpret','run') and 0<len(rows)<=280,'invalid lid track')
    track=np.column_stack((np.arange(len(rows)),rows[:,[0,11,14]]))
    with tempfile.TemporaryDirectory() as temp:
        (Path(temp)/'lid.json').write_text(json.dumps(track.tolist(),allow_nan=False))
        program,width=('lash.nex',6) if lashes else ('lid.nex',5)
        text=subprocess.check_output([nex.resolve(),mode,HERE/program],cwd=temp,env=ENV,timeout=30)
    result=np.stack([vector(line,width) for line in text.splitlines()])
    require(result.shape==(len(rows),width) and np.isfinite(result).all(),'invalid lid schedule')
    return result


def local(uv,eye):
    x,y,r,h,t=eye
    u,v=uv[...,0]-x,uv[...,1]-y
    c,s=np.cos(t),np.sin(t)
    return (c*u+s*v)/r,(c*v-s*u)/h


def lookup(image,x,y):
    return cv2.remap(image,np.asarray(x,'f').reshape(-1,1),
                     np.asarray(y,'f').reshape(-1,1),cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)[:,0]


# Regular coordinates in eye space, independent of lens scale and yaw.
X,Y=np.meshgrid(np.arange(-60,61,dtype='f')/48,np.arange(-42,60,dtype='f')/18)


class Patch:
    def __init__(self,uv,eye,rgb):
        q,b=local(uv,eye)
        # Fit screen <- material then refine on the nonlinear depth surface.
        i,j=np.nonzero((abs(q)<1.18)&(abs(b)<2))
        require(len(i)>55,'eye outside the view')
        affine=np.linalg.lstsq(np.stack([q[i,j],b[i,j],np.ones(len(i))],1),
                               np.stack([j,i],1),rcond=None)[0].astype('f')
        x,y=(np.stack([X,Y,np.ones_like(X)],-1)@affine).reshape(-1,2).T
        limits=np.array([q.shape[1]-1,q.shape[0]-1])
        chart=np.stack([q,b],-1)
        target=np.stack([X,Y],-1).reshape(-1,2)
        for _ in range(4):
            residual=target-lookup(chart,x,y)
            step=np.clip(residual@affine[:2],-2,2)
            x+=step[:,0]
            y+=step[:,1]
        ok=(np.linalg.norm(target-lookup(chart,x,y),axis=1)<.13)
        ok&=(x>=0)&(x<limits[0])&(y>=0)&(y<limits[1])
        self.valid=ok.reshape(X.shape).astype('f')
        self.rgb=lookup(rgb.astype('f'),x,y).reshape(*X.shape,3)
        self.fold=self.ridge()

    def ridge(self):
        # Estimate one closed lash line. Penalize distant brows, not the
        # position of a pupil. Fit curvature in the central aperture only.
        lum=gray(self.rgb)
        core=(abs(X[0])<=.77)
        bands=lum[:,core]
        curve=Y[:,core]
        # A trough needs brighter skin on both sides. A shadow which
        # only darkens toward the cheek is a poor lash reference.
        ref=.5*(np.roll(bands,9,axis=0)+np.roll(bands,-9,axis=0))
        cost=bands-ref+3*(curve-.26)**2
        cost[((curve< -1.1)|(curve>2.24))|(self.valid[:,core]<.99)]=1e4
        at=np.argmin(cost,axis=0)
        line=curve[at,np.arange(len(at))]
        q=X[0,core]
        weight=np.clip((-cost[at,np.arange(len(at))])/50,.04,1.)
        coefficients=np.polyfit(q,line,2,w=weight)
        return np.clip(np.polyval(coefficients,X[0]),-.84,2.18).astype('f')

    def sample(self,q,y):
        return lookup(self.rgb,60+48*q,42+18*y),lookup(self.valid,60+48*q,42+18*y)


def disks(nex,rig,style,rows,mode='run'):
    require(mode in ('interpret','run') and 0<len(rows)<=280,'invalid eye track')
    profile=[]
    for (x,y,r,h,t),(u,v,radius) in zip(rig['eyes'],style['eyes']):
        c,s=np.cos(t),np.sin(t)
        profile.append([r,h,radius,c*(u-x)+s*(v-y),c*(v-y)-s*(u-x)])
    profile.append(rows[:,44:50].tolist())
    with tempfile.TemporaryDirectory() as temp:
        (Path(temp)/'globe.json').write_text(json.dumps(profile,allow_nan=False))
        text=subprocess.check_output([nex.resolve(),mode,HERE/'globe.nex'],cwd=temp,env=ENV,timeout=30)
    result=np.stack([vector(line,7) for line in text.splitlines()]).reshape(len(rows),2,7)
    require(np.isfinite(result).all(),'invalid corneal projection')
    return result


def expose_globe(rgb,uv,rig,controls,row,style,*,rims=None):
    dst=rgb.copy()
    for side,(eye,control) in enumerate(zip(rig['eyes'],controls)):
        x,y=local(uv,eye)
        pts=np.nonzero((abs(x)<1.26)&(abs(y)<2.2))
        q,b=x[pts],y[pts]
        a1,a2,a3,b1,b2,b3,veil=control
        rho=np.hypot(a1*q+a2*b+a3,b1*q+b2*b+b3)
        arch=np.maximum(0,1-q*q)
        top=arch*(-1+.21*row[14])
        bottom=arch*(1-.55*row[14])
        if rims is not None:
            bottom=bottom+rims[side].edge(q)
        gate=smooth((b-top+.07)/.42)*smooth((bottom-b+.07)/.36)*smooth((1-abs(q))/.34)
        color=rgb[pts].astype('f')
        lum=gray(color)
        skin=(b>1.05)&(b<1.93)&(abs(q)<.75)
        require(skin.any(),'unmeasurable lid exposure')
        edge=np.median(lum[skin])
        white=np.clip(45+.51*edge,63,134)*(.71+.29*smooth((b-top)/1.14))*(1-.29*q*q)
        floor=white[:,None]*[1.02,1.,.97]
        # Restore sclera where the original iris has vacated the aperture.
        # Suppress diffuse return from the pupil but preserve specular light.
        sclera=smooth((rho-.86)/.31)*veil
        # Head rotation reveals more of the globe. Keep the original
        # frontal appearance when the iris is already nearly centred.
        offset=abs(style['eyes'][side][0]-eye[0])/style['eyes'][side][2]
        travel=smooth(abs(row[1])/18.)
        gate*=smooth(offset/.48)*(.23+.77*travel)
        sclera*=smooth(offset/.57)
        pupil=smooth((row[19]+.24-rho)/.29)
        ring=smooth((rho-.65)/.32)*smooth((1.13-rho)/.15)
        shade=(.47*pupil+.36*ring)*(1-smooth((lum-47)/55))
        corrected=color+np.maximum(0,floor-color)*sclera[:,None]-color*shade[:,None]
        dst[pts]=np.clip(np.rint(color+(corrected-color)*gate[:,None]),0,255)
    return dst


class Eyelids:
    def __init__(self,nex,chart,rows,load,*,lashes=False):
        self.chart,self.rows,self.load=chart,rows,load
        self.lashes=lashes
        self.motion=schedule(nex,rows,lashes=lashes)
        self.disks=disks(nex,chart.rig,chart.style,rows)
        self.cache={}

    def keys(self,k):
        if k not in self.cache:
            require(self.rows[k,0]==self.chart.role,'unexpected blink actor')
            uv=full(self.chart.sample(self.rows[k])[...,:2])
            data=self.load(k)
            self.cache[k]=[Patch(uv,eye,data) for eye in self.chart.rig['eyes']]
        return self.cache[k]

    def frame(self,k,rgb):
        rest,peak,phase,top,base=self.motion[k,:5]
        if self.lashes and peak>=0:
            from lashes import contact
            return contact(self,k,rgb)
        if phase==1:
            return rgb,0
        if peak<0:
            uv=full(self.chart.sample(self.rows[k])[...,:2])
            dst=expose_globe(rgb,uv,self.chart.rig,self.disks[k],self.rows[k],self.chart.style)
            return dst,int(np.count_nonzero(np.any(dst!=rgb,axis=-1)))
        closed=self.keys(int(peak))
        opened=self.keys(int(rest))
        uv=full(self.chart.sample(self.rows[k])[...,:2])
        dst=rgb.copy()
        for eye,shut,awake in zip(self.chart.rig['eyes'],closed,opened):
            x,y=local(uv,eye)
            ids=np.nonzero((abs(x)<1.19)&((y> -2.02)&(y<2.88)))
            q,b=x[ids],y[ids]
            arch=np.maximum(0,1-q*q)
            # The lashes become nearly tangent at the corners.
            # Regularize weak or oblique ridges with a shallow convex arc.
            seam=np.interp(q,X[0],shut.fold)
            # When the actor closes below the lower rim, the skin
            # travels further and occludes the globe sooner.
            drop=smooth((shut.fold[60]-.68)/.97)
            arc=shut.fold[60]-(.13+.67*drop)*q*q
            ridge=seam
            seam=.62*seam+.38*arc
            phase_lid=phase+.12*drop*phase*(1-phase)
            remain=(1-phase_lid)/max(1-phase,1e-6)
            upper=top*arch*remain+phase_lid*seam
            lower=base*arch*remain+phase_lid*seam
            # Advect the upper and lower skin separately to the SAME
            # closure curve. Do not cross-fade two differently placed lashes.
            up=np.maximum(0,upper-b)
            down=np.maximum(0,b-lower)
            v=ridge-up*(2.32+ridge)/np.maximum(2.32+upper,.3)
            low=ridge+.40+down*(2.70-ridge)/np.maximum(3.1-lower,.3)
            edge=smooth((b-upper+.15)/.43)
            line,ok1=shut.sample(q,v)
            skin,ok2=shut.sample(q,low)
            globe,ok3=awake.sample(q,b-.90*np.maximum(0,lower-arch))
            light=smooth((lower-b+.13)/.46)*smooth((1.-abs(q))/.43)
            light*=1-smooth((upper-arch*.68)/.61)
            # The upper skin shadows the globe at contact.
            globe*=np.expand_dims(.61+.39*smooth((b-upper)/.62),1)
            beneath=skin+(globe-skin)*light[:,None]
            surface=line+(beneath-line)*edge[:,None]
            lashes=np.exp(-.5*((b-upper-.012)/.16)**2)*arch
            strength=.35*smooth((gray(line)-29)/54)
            surface*=1-(strength*lashes)[:,None]
            area=smooth((1.17-abs(q))/.37)*smooth((1.99+b)/.71)*smooth((1.99+.84*drop-b)/.71)
            weight=area*np.minimum(np.minimum(ok1,ok2),ok3)*smooth(phase/.36)
            dst[ids]=np.clip(np.rint(rgb[ids]+weight[:,None]*(surface-rgb[ids])),0,255)
        return dst,int(np.count_nonzero(np.any(dst!=rgb,axis=-1)))
