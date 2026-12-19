"""A two-plane rail approach, registered head relief and shutter samples."""
import subprocess
from types import SimpleNamespace

import numpy as np
from PIL import Image

from direction import NEURAL, STAGE
from articulation import interpolate
from depth_take import rgb8
from nocturne import Head, full, light_frame, corneas
from nocturne_take import anchors
from parallax import smooth
from portrait_cast import anchor, manifest
from portrait_take import decoder
from recast import matte
from render import digest,vector
from weather import strands,blow
from worker import require


def shower(nex,frames,wind):
    raw=subprocess.check_output([str(nex.resolve()),'run',str(STAGE/'rain.nex'),
                                 str(frames),'20','1021',str(wind)],timeout=45)
    samples=np.stack([vector(line,196*5) for line in raw.splitlines()])
    require(samples.shape==(frames,980),'shutter count')
    return samples.astype('f').reshape(frames,196,5)


def expose(linear,drops,energy,mask):
    """Integrate a projected line segment against a Gaussian lens footprint."""
    h,w=linear.shape[:2]
    streak=np.zeros((h,w),dtype='f')
    for x,y,dx,dy,z in drops:
        if x<0 or x>=w or y<0 or y>=h:
            continue
        sigma=.52+2.1*abs(1./z-1./4.)
        radius=3*sigma
        x0=max(0,int(x-abs(dx)-radius))
        x1=min(w,int(x+abs(dx)+radius)+1)
        y0=max(0,int(y-radius))
        y1=min(h,int(y+dy+radius)+1)
        u=np.arange(x0,x1,dtype='f')[None,:]+.5-x
        v=np.arange(y0,y1,dtype='f')[:,None]+.5-y
        k=np.clip((u*dx+v*dy)/(dx*dx+dy*dy),0,1)
        a=(.017+.039*energy)/(sigma*sigma)
        if mask is not None and z>2.2:
            a=a*(1-mask[y0:y1,x0:x1])
        streak[y0:y1,x0:x1]+=a*np.exp(-.5*((u-k*dx)**2+(v-k*dy)**2)/(sigma*sigma))
    linear+=streak[...,None]*np.array([.64,.78,.96],dtype='f')


def approach(field,phase):
    # Rail and ground converge at the same point. Camera translates along
    # the track. Inverse depths depend on different vanishing lines.
    y,x=np.indices((256,256),dtype='f')*2+1
    dx,dy=x-40,y-336
    wall=smooth((y-344+1.07*x)/18)*smooth((346+.29*x-y)/12)
    rail=np.maximum(0,dx/470)*wall
    pavement=np.maximum(0,dy/173)
    disparity=np.maximum(rail,pavement)
    scale=1/(1+.102*phase*disparity)
    return interpolate(field,(39+dx*scale)/2,(335+dy*scale)/2)


def rigged_head(rig,mask):
    head=Head(rig)
    # Let the environment remain stationary. Spread the silhouette
    # transition so compression stays bounded for the calibrated turn.
    protect=full(full(mask))[...,0]
    for axis in [0,1]:
        r=10
        p=np.pad(protect.swapaxes(axis,0),((r,r),(0,0)),mode='edge')
        acc=np.pad(p.cumsum(axis=0,dtype='d'),((1,0),(0,0)))
        protect=((acc[2*r+1:]-acc[:-2*r-1])/(2*r+1)).swapaxes(axis,0).astype('f')
    head.depth*=protect
    head.weight*=protect
    return head,protect


def render(a,job,rows,signals,ticks,control=None):
    v=job['picture']
    n=len(rows)-1
    timing=v['score']
    orig,style=(manifest(NEURAL/'portraits'/name) for name in ('sol-rig.json','sol-style.json'))
    inputs=SimpleNamespace(actor=a.assets/'actor',pose=a.assets/'pose',scene=a.assets/'scene',nex=a.nex)
    target,lids,rig,shift,_,_=anchors(inputs,orig,style)
    mask=matte(a.nex,v['scene'])
    head,protect=rigged_head(rig,mask)
    if control=='original':
        head=Head(rig)
    flow=strands(a.nex,n+1,20,v['wind'],style,rig,shift)
    prepare,decode=decoder(a.weights/'taesd_decoder.safetensors',a.backend)
    field,closed=prepare(target),prepare(lids)
    cut=round(n*.15) if v['opening'] and not control else 0
    if cut:
        z,_,opening,_=anchor(a.assets/'platform')
        require(opening==v['opening'],'unexpected rail plate')
        plate=prepare(z)
    drops=shower(a.nex,n,v['wind']) if job['sound']['rain'] and not control else None
    for k in ticks:
        s=signals[k]
        step=None
        if k<cut:
            live=approach(plate,k/cut)
            linear=np.clip(decode(live),0,1)**2.2
            linear*=np.array([.64,.68,.74],dtype='f')
            face=None
        else:
            uv,normals,step=head.project(s[4])
            dx=flow(k)
            if control!='original':
                dx*=protect
            live=head.features(uv,rows[k],blow(field,dx),closed)
            rgb=decode(live)
            if control in ('original','pinned'):
                yield k,rgb8(rgb),step
                continue
            linear=light_frame(rgb,head,uv,normals,s)
            inside=interpolate(protect[...,None],(uv[...,0]-1)*.5,(uv[...,1]-1)*.5)
            face=full(inside)[...,0]
            if control!='baseline':
                # Diffuse bounce on the character in deep shadow. Retain the
                # generated high frequencies and keep emissive surfaces intact.
                shade=1-smooth(linear.mean(axis=2)/.11)
                linear+=np.clip(rgb,0,1)**2.2*(shade*face)[...,None]*np.array([.116,.089,.076],dtype='f')
            corneas(linear,uv,rig,style,shift,rows[k],s)
        if drops is not None:
            expose(linear,drops[k],float(s[2]),face)
        yield k,rgb8(np.maximum(linear,0)**(1/2.2)),step
