"""Drive a second expression layer on the neutral neural feature plane."""
from pathlib import Path
import hashlib
import subprocess

import numpy as np
from PIL import Image

from articulation import interpolate
from parallax import smooth
from render import vector
from worker import require

PROGRAM=Path(__file__).with_name('gesture.nex')


def enabled(line):
    return line.rstrip(' ').split(' ')[-1] in ('gesto','act')


def motion(exe,spec,mode='run'):
    n=spec['intervals']
    cues=spec['cues']
    require(spec['fps']==20 and n in (160,280) and 1<=len(cues)<=n//40
            and all(len(c)==9 for c in cues),'invalid gesture clock')
    args=[n,len(cues),*sum(cues,[])]
    raw=subprocess.check_output([exe,mode,PROGRAM,*map(str,args)],timeout=30)
    path=np.stack([vector(row,8) for row in raw.splitlines()])
    require(path.shape==(n,8) and np.array_equal(path[:,0],np.arange(n))
            and np.all(abs(path[:,1:])<=[6.61,.28,.28,.07,.07,.072,.048])
            and not path[0].any(),'invalid gesture schedule')
    return path[:,1:]


def arches(portrait,eyes):
    # In face coordinates, search for a short dark ridge above each lid.
    # Penalize outliers across the width so a strand of hair is insufficient.
    with Image.open(portrait,formats=['PNG']) as image:
        require(image.size==(512,512) and image.mode=='RGB','invalid gesture portrait')
        value=np.asarray(image,dtype='f')@np.array([.24,.68,.08],dtype='f')
    offsets=[]
    for x,y,r,h,t in eyes:
        c,s=np.cos(t),np.sin(t)
        v,u=np.mgrid[0:37,0:23].astype('f')
        v=.43+v*.033
        u=u*.057-.627
        def sample(z):
            return interpolate(value[...,None],x+r*(u*c+z*s)-.5,y+r*(u*s-z*c)-.5)[...,0]
        center=sample(v)
        score=np.median(.6*sample(v+.32)+.4*sample(v-.28)-center,axis=1)
        score-=6*abs(v[:,0]-1)
        score[v[:,0]<h/r+.19]=-np.inf
        best=int(score.argmax())
        offsets.append(round(float(v[best,0]),4) if score[best]>4 else 1.)
    return offsets


def displacement(uv,rig,offsets,packet):
    # Inverse map in the local tangent axes of the two brows and mouth.
    # Occlusion, the eyelid state and the eye shader remain downstream.
    x,y=np.moveaxis(uv,-1,0)
    moved=uv.copy()
    for (cx,cy,r,h,t),arc,raise_by in zip(rig['eyes'],offsets,packet[1:3],strict=True):
        if not raise_by:
            continue
        c,s=np.cos(t),np.sin(t)
        u=((x-cx)*c+(y-cy)*s)/r
        v=((x-cx)*s-(y-cy)*c)/r
        window=smooth((v-h/r-.02)/.55)*smooth((1.84-abs(u))/.66)
        muscle=window*np.exp(-.54*u*u-1.81*(v-arc-.5*raise_by)**2)
        dy=r*raise_by*muscle
        moved[...,0]-=dy*s
        moved[...,1]+=dy*c
    if np.any(packet[3:]):
        cx,cy,r,t=rig['mouth']
        c,s=np.cos(t),np.sin(t)
        u=((x-cx)*c+(y-cy)*s)/r
        v=((y-cy)*c-(x-cx)*s)/r
        rim=smooth((1.64-abs(u))/.57)*smooth((1.23-abs(v))/.64)
        # Preserve the contact line in closed-mouth performances. Stretch
        # the tissue around it, tapering into the jaw and mobile corners.
        rim*=1-smooth((.92-abs(u))/.36)*smooth((.39-abs(v-.05))/.25)
        corners=packet[3]*np.exp(-3*(u+.83)**2)+packet[4]*np.exp(-3*(u-.83)**2)
        dy=corners*np.exp(-3.9*v*v)+packet[5]*smooth((v+.18)/.43)*np.exp(-1.28*u*u-1.5*v*v)
        dx=packet[6]*u*np.exp(-.61*u*u-2.1*v*v)
        moved[...,0]+=r*rim*(dx*c-dy*s)
        moved[...,1]+=r*rim*(dx*s+dy*c)
    return moved


def gaze(row,delta,rig,style):
    if not delta or row[8]>=.86:
        return row
    # Reserve space for a visible pupil inside both registered apertures.
    # Limit only the added excursion, never move the eyes in opposite ways.
    direction=np.sign(delta)
    limit=18.
    for (x,y,r,_,roll),(ix,iy,radius) in zip(rig['eyes'],style['eyes'],strict=True):
        offset=(ix-x)*np.cos(roll)+(iy-y)*np.sin(roll)
        span=(.83*r-.39*radius-direction*offset)/(1.14*r)
        limit=min(limit,np.rad2deg(np.arcsin(np.clip(span,0,1))))
    active=row.copy()
    active[0]+=direction*min(abs(delta),max(0,limit-direction*row[0]))
    return active


class Gesture:
    def __init__(self,exe,spec,portrait,optical,style,rows):
        self.offsets=arches(portrait,optical['eyes'])
        self.packets=motion(exe,spec)
        self.gazes=[gaze(row,p[0],optical,style) for row,p in zip(rows[:-1],self.packets,strict=True)]
        self.info=dict(version='nex-gesture/1',brow_offsets=self.offsets,
                       trajectory=hashlib.sha256(self.packets.astype('<f8').tobytes()).hexdigest(),
                       gaze_degrees=[float(row[0]) for row in self.gazes])
