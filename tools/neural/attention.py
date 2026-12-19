"""Bind a time score to a calibrated generated actor. No RGB feedback."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from depth_keys import publish
from parallax import numbers,smooth
from portrait_cast import anchor,manifest
from render import HERE,vector
from worker import integer,parse_job,require


def score(nex,spec):
    require(type(spec) is dict and set(spec)=={'fps','intervals','still','cues','blinks'},'score fields')
    fps,n,still,cues,blinks = (spec[k] for k in ('fps','intervals','still','cues','blinks'))
    require(integer(fps,16,30) and fps in (16,20,24,30) and integer(n,fps,959)
            and type(still) is bool,'clock')
    require(type(cues) is list and 1<=len(cues)<=16 and type(blinks) is list and len(blinks)<=10,'cue count')
    end = 0
    for cue in cues:
        require(numbers(cue,[(0,n/fps)]*4+[(-14,14),(-7,7),(-1,1),(0,1),(-8,8)]),'cue limits')
        a,b,c,d = cue[:4]
        require(end<=a and b-a>=.25 and c>=b and d-c>=.25 and (not still or cue[8]==0),'cue overlap or timing')
        end = d
    require(all(integer(t,4,n-6) for t in blinks) and
            all(b-a>=.36*fps for a,b in zip(blinks,blinks[1:])),'blink timing')
    args = [n+1,fps,len(cues),*sum(cues,[]),len(blinks),*blinks]
    raw = subprocess.check_output([str(nex.resolve()),'run',str(HERE/'attention.nex'),*map(str,args)],
                                  env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=30)
    rows = np.stack([vector(line,10) for line in raw.splitlines()])
    require(rows.shape==(n+1,10) and not rows[[0,-1]].any(),'endpoints or count')
    if still:
        rows[:,9]=0
    return rows


def register(observation,job):
    require(len(observation['faces'])==1,'expected a single face in the clean generated portrait')
    face = observation['faces'][0]
    def region(name):
        p = np.array(face[name],dtype='d')*512
        require(p.ndim==2 and p.shape[1]==2 and 4<=len(p)<=64 and p.min()>=0 and p.max()<=512,
                'invalid detected region')
        return p
    eyes = []
    for key in ('leftEye','rightEye'):
        p = region(key)
        left,right = p[p[:,0].argmin()],p[p[:,0].argmax()]
        dc = right-left
        # Relative to the line through both canthi. Eye width sets the scale.
        rot = np.arctan2(dc[1],dc[0])
        h = np.ptp(p@np.array([-np.sin(rot),np.cos(rot)]))
        eyes.append(list(map(float,[*p.mean(0),np.linalg.norm(dc)/2,h/2,rot])))
    eyes.sort()
    lips = region('outerLips')
    sides = lips[[lips[:,0].argmin(),lips[:,0].argmax()]]
    x,y = sides.mean(0)
    u,v = sides[1]-sides[0]
    mouth = list(map(float,[x,y,np.hypot(u,v)/2,np.arctan2(v,u)]))
    nose = region('nose').mean(0)
    rig = dict(job=job,eyes=eyes,mouth=mouth,nose=nose.tolist())
    validate(rig)
    return rig


def validate(rig):
    require(type(rig) is dict and set(rig)=={'eyes','mouth','nose','job'},'actor fields')
    job = parse_job(rig['job'])
    require(job.width==job.height==512 and not job.regions,'subject job')
    eyes = rig['eyes']
    require(type(eyes) is list and len(eyes)==2 and all(
        numbers(p,[(32,480),(48,400),(15,65),(3,26),(-.5,.5)]) and
        .12<=p[3]/p[2]<=.65 and p[2]<min(p[0],512-p[0]) for p in eyes),'eye framing')
    a,b = eyes
    span = b[0]-a[0]
    require(a[2]+b[2]<span and 60<=span<=265 and abs(b[1]-a[1])<.36*span,'eye baseline')
    require(numbers(rig['mouth'],[(36,476),(76,476),(24,104),(-.5,.5)])
            and numbers(rig['nose'],[(32,480),(40,470)]),'mouth and nose')
    x,y,r,_ = rig['mouth']
    u,v = rig['nose']
    require(a[0]<x<b[0] and a[0]<u<b[0] and max(a[1],b[1])<v<y
            and y-v>=.18*span and r<min(x,512-x) and .18<r/span<.78,'face layout')


def lens(rig,row,still=False):
    # Derive scale and pivot once in the coordinate system of the neutral face.
    a,b = rig['eyes']
    span = b[0]-a[0]
    spec = dict(face=[(a[0]+b[0])*.5,(a[1]+b[1])*.5+.37*span,min(170,1.21*span),0],
                camera=[800,0,0,1900,3100],object=[300,0,0,60,0,0])
    yaw,breath = row[7],row[9]
    view = dict(x=0.,z=0.,pan=0.,yaw=yaw,roll=.12*yaw+.21*breath,
                breath=.46*breath,nod=0. if still else .22*row[4]+.1*breath)
    return spec,view


def sphere(x,y,azimuth,elevation,r):
    # Orthographic ray through the visible hemisphere and inverse rotation.
    z = np.sqrt(np.maximum(0,r*r-x*x-y*y))
    a,b = np.deg2rad([azimuth,elevation])
    yp,zp = np.cos(b)*y-np.sin(b)*z,np.sin(b)*y+np.cos(b)*z
    return np.cos(a)*x-np.sin(a)*zp,yp


def coordinates(x,y,rig,row,mouth_only=False):
    az,el,brow,left,right,lid,cheek,_,blink,_ = row
    if mouth_only:
        az=el=brow=lid=cheek=0.
    cx,cy,r,roll = rig['mouth']
    c,s = np.cos(roll),np.sin(roll)
    u,v = ((x-cx)*c+(y-cy)*s)/r,((y-cy)*c-(x-cx)*s)/r
    a = np.abs(u)
    rim = smooth((1.92-a)/.64)*smooth((1.31-abs(v))/.67)
    w = (left+(right-left)*smooth((u+.55)/1.1))*rim
    jaw = (.14+.86*np.minimum(1,u*u/1.22)+.49*v*np.exp(-2.8*u*u))
    dx = -.115*w*u*np.exp(-.92*(a-.9)**2-2.5*v*v)
    dy = .195*w*jaw*np.exp(-3.2*np.maximum(0,a-1.16)**2-1.68*v*v)
    X = x+r*(dx*c-dy*s)
    Y = y+r*(dy*c+dx*s)
    gate = np.zeros_like(x)
    lid_x,lid_y = x.copy(),y.copy()
    for side,(cx,cy,r,h,roll) in zip((-1.,1.),rig['eyes']):
        c,s = np.cos(roll),np.sin(roll)
        u,v = ((x-cx)*c+(y-cy)*s)/r,((y-cy)*c-(x-cx)*s)/r
        t = h/r
        # Orbicular contraction and oblique cheek lift, delayed relative to lips.
        # Scale lid excursion with the measured opening, not just eye width.
        width = np.exp(-.86*u**2)
        lower = width*np.exp(-6.1*(v-t-.06)**2)
        upper = width*np.exp(-8.4*(v+t)**2)
        pad = np.exp(-.65*(u-.35*side)**2-1.4*(v-1.04)**2)
        arch = np.exp(-.63*(u+.25*side)**2-4.1*(v+1.02)**2)
        skin = smooth((2.05-abs(u))/.7)*smooth((2.24-abs(v))/.65)
        dv = skin*(lid*t*(.49*lower-.21*upper)+.151*cheek*pad+.158*brow*arch)
        du = skin*(-side*.055*cheek*pad-.033*brow*side*arch)
        # Move the globe under the opening. Lid edges and lashes stay on the skin.
        U,V = u+du,v+dv
        opening = t*np.maximum(0,1-(U/1.02)**2)
        eye = smooth((opening+.035-abs(V))/(.48*t+.035))*smooth((.98-abs(U))/.32)
        p,q = sphere(U,V,az,el,1.14)
        du += eye*(p-U)
        dv += eye*(q-V)
        X += r*(du*c-dv*s)
        Y += r*(dv*c+du*s)
        if blink>0:
            travel = (1-blink)*2.1*t*np.maximum(0,1-(u/1.04)**2)
            edge = t-travel
            mask = smooth((1.48-(u/1.17)**2-(v/(2.15*t))**2)/.61)
            alpha = mask*smooth((edge+.34*t-v+1.65*t*smooth((blink-.6)/.38))/(.7*t))*smooth(blink/.37)
            gate = np.maximum(gate,alpha)
            drop = r*travel*smooth((v+2.2*t)/(1.7*t))
            lid_x = np.where(alpha>0,x-drop*s,lid_x)
            lid_y = np.where(alpha>0,y+drop*c,lid_y)
    return X,Y,lid_x,lid_y,gate


if __name__=='__main__':
    p = argparse.ArgumentParser(description='Register an actor once from a clean 512 px generated portrait.')
    for key in ('actor','observation','out'):
        p.add_argument('--'+key,type=Path,required=True)
    a = p.parse_args()
    require(not a.out.exists() and not a.out.is_symlink(),'choose a fresh rig name')
    _,_,job,_ = anchor(a.actor)
    publish(a.out,register(manifest(a.observation),job))
