"""NEX parallax plans and a calibrated portrait relief. No monocular depth model."""
import os
import subprocess

import numpy as np

from render import HERE, vector
from worker import integer, require, parse_job

FIELDS = ('time','x','z','pan','yaw','roll','nod','breath','near_x','near_scale',
          'wind','far_x','far_scale','face_scale')


def numbers(v,limits):
    return type(v) is list and len(v)==len(limits) and all(
        type(x) in (float,int) and lo<=x<=hi for x,(lo,hi) in zip(v,limits))


def validate(spec):
    require(type(spec) is dict and set(spec)=={'subject','prop','camera','face','object',
            'seconds','fps','stride','restart','guide'},'shot fields')
    a,b = [parse_job(spec[k]) for k in ('subject','prop')]
    require(all((v.width,v.height)==(512,512) and not v.regions for v in (a,b))
            and all('protect' not in spec[k] for k in ('subject','prop')),'plain square jobs required')
    require(integer(spec['seconds'],1,12) and type(spec['fps']) is int and spec['fps'] in (4,8,12,16,20,24)
            and integer(spec['stride'],1,6) and spec['fps']%spec['stride']==0,'invalid clock')
    ticks = spec['seconds']*spec['fps']
    require(integer(spec['restart'],(a.steps+1)//2,a.steps-2)
            and type(spec['guide']) in (float,int) and 0<=spec['guide']<=.95,'restart or guide')
    calls = a.steps+b.steps+ticks//spec['stride']*(a.steps-spec['restart'])
    require(ticks<=240 and ticks//spec['stride']<=60 and calls<=256,'shot budget')
    require(numbers(spec['face'],[(80,432),(80,390),(40,170),(-15,15)]),'face pivot, radius, turn')
    require(numbers(spec['camera'],[(256,1400),(-400,400),(0,300),(800,5000),(900,12000)]),
            'camera lens, travel, push, face and far distance')
    require(numbers(spec['object'],[(240,4900),(-1024,1024),(-600,600),(48,900),(0,15),(0,10)]),
            'prop distance, start x, start y, width, gust and defocus')
    f,rail,push,mid,far = spec['camera']
    near = spec['object'][0]
    require(near<mid<far and push<=.4*near,'depth planes overlap')
    return calls


def plan(nex,spec):
    validate(spec)
    near,start,_,_,gust,_ = spec['object']
    args = [spec['seconds'],spec['fps'],*spec['camera'],near,start,spec['face'][3],gust]
    raw = subprocess.check_output([str(nex.resolve()),'run',str(HERE/'lens.nex'),*map(str,args)],
                                  env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=30)
    rows = [dict(zip(FIELDS,vector(line,len(FIELDS)).tolist())) for line in raw.splitlines()]
    require(len(rows)==spec['seconds']*spec['fps']+1 and
            all(r['time']==i/spec['fps'] for i,r in enumerate(rows)),'incomplete clock')
    return rows


def smooth(x):
    t = np.clip(x,0,1)
    return t*t*(3-2*t)


def relief(x,y,r,spec):
    """Forward project the original camera rays after head and camera motion."""
    cx,cy,radius,_ = spec['face']
    f,_,_,mid,far = spec['camera']
    rx,ry = (x-cx)/radius,(y-cy)/radius
    radial = np.sqrt(rx*rx+((ry+.09)/1.34)**2)
    head = smooth((1.8-radial)/.98)
    body = smooth((ry-.60)/.86)*smooth((2.7-np.abs(rx))/1.2)
    actor = np.maximum(head,body)
    # Smooth inverse depth across the shoulder silhouette. In the central
    # cap the relief is ellipsoidal, with a small extra rise for the nose.
    bulge = np.maximum(0,1-.60*radial**2)**2
    nose = np.exp(-((rx/.21)**2+((ry-.12)/.29)**2))
    raised = radius*mid/f*(.48*bulge+.13*nose)
    depth = 1/(1/far+actor*(1/mid-1/far))-raised
    X,Y = (x-256)*depth/f,(y-256)*depth/f
    px,py = (cx-256)*mid/f,(cy-256)*mid/f
    angle,roll = np.deg2rad(r['yaw'])*head,np.deg2rad(r['roll'])*head
    # Right-handed yaw around the head centre followed by in-plane roll.
    u = np.cos(angle)*(X-px)-np.sin(angle)*raised
    z = depth-np.sin(angle)*(X-px)+(1-np.cos(angle))*raised-r['z']
    v = Y-py
    xx = px+np.cos(roll)*u-np.sin(roll)*v-r['x']
    yy = py+np.sin(roll)*u+np.cos(roll)*v
    yy += mid/f*(head*radius*.067*r['nod']-actor*radius*.035*r['breath'])
    return 256+f*xx/z+r['pan'],256+f*yy/z,z,head


def inverse(r,spec):
    # Fixed-point inversion of a small displacement field. Reject folds
    # and nonconvergence before loading any checkpoint.
    y,x = np.indices((64,64),dtype='d')*8+4
    u,v = x,y
    for _ in range(40):
        s,t,_,_ = relief(u,v,r,spec)
        if max(np.max(abs(s-x)),np.max(abs(t-y)))<1e-5:
            break
        u,v = u+.87*(x-s),v+.87*(y-t)
    s,t,z,head = relief(u,v,r,spec)
    err = float(np.hypot(s-x,t-y).max())
    dx,dy = np.diff(u,axis=1)/8,np.diff(u,axis=0)/8
    ex,ey = np.diff(v,axis=1)/8,np.diff(v,axis=0)/8
    det = min((dx[:-1]*ey[:,:-1]-ex[:-1]*dy[:,:-1]).min(),
              (dx[1:]*ey[:,1:]-ex[1:]*dy[:,1:]).min())
    outside = ((u<4)|(v<4)|(u>508)|(v>508))[4:-4,4:-4]
    require(err<.02 and det>.15 and not outside.any() and z.min()>spec['object'][0]-r['z'],
            f"invalid projection at {r['time']:.3f}s, error {err:.4g}, min area {det:.4g}, outside {outside.sum()}")
    return (np.stack(((u-x)/8,(v-y)/8),-1).astype('f'),head[...,None].astype('f'),
            dict(error_px=err,min_area=float(det),min_depth=float(z.min())))


def alignment(origin,target,spec):
    """Address a source-frame residual from the target grid in anchor coordinates."""
    y,x = np.indices((64,64),dtype='d')*8+4
    u,v = x+8*target[:,:,0],y+8*target[:,:,1]
    s,t,_,_ = relief(u,v,origin,spec)
    return (s/8-.5).astype('f'),(t/8-.5).astype('f')
