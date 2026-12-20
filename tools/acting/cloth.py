"""Recover enclosed garment gaps from the original subject and current lights."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image

from fiber import bank
from worker import require
from nocturne import light_frame,full
from parallax import smooth
from articulation import interpolate
from camera import expose

PROGRAM=Path(__file__).with_name('cloth.nex')


def vote(exe,packed,mode='run'):
    n=len(packed)
    require(0<n<=32768 and packed.dtype==np.uint8 and packed.shape==(n,6,3),'bad cloth banks')
    pixels=np.zeros((((n+127)//128)*128,6,3),np.uint8)
    pixels[:n]=packed
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        Image.fromarray(pixels.reshape(-1,768,3)).save(root/'banks.png')
        subprocess.run([exe,mode,PROGRAM],cwd=tmp,check=True,timeout=60,
                       env=dict(os.environ,NEX_NO_UPDATE='1'),stdout=subprocess.PIPE)
        with Image.open(root/'cloth.png',formats=['PNG']) as im:
            require(im.mode=='RGB' and im.size==(128,len(pixels)//128),'invalid cloth vote')
            values=np.asarray(im).reshape(-1,3)[:n]
    require((values[:,0]<=values[:,1:].min(1)).all(),'invalid cloth weights')
    return values


def solve(exe,rgb,a,eyes,mouth):
    require(rgb.shape==(512,512,3) and rgb.dtype==np.uint8 and a.shape==(512,512)
            and np.all((0<=a)&(a<=1)),'invalid garment inputs')
    d=eyes[1][0]-eyes[0][0]
    require(30<=d<=200,'invalid face scale')
    y,x=np.indices(a.shape)
    # Require support on both sides and above, while leaving the bottom
    # open. Holes cut through the last scan line of a portrait are common.
    solid=a>=.96
    left=np.maximum.accumulate(np.where(solid,x,-512),axis=1)
    right=np.minimum.accumulate(np.where(solid,x,1024)[:,::-1],axis=1)[:,::-1]
    above=np.maximum.accumulate(np.where(solid,y,-512),axis=0)
    span=right-left
    rise=y-above
    inner=(left>=0)&(right<512)
    exterior=(~inner)&(a<=.002)
    use=(a<.96)&inner&(span<.72*d)&(rise<.67*d)&(y>mouth[1]+1.20*d)
    result=np.zeros_like(a,dtype=np.uint8)
    if not exterior.any() or not (use&(a<=.25)).any():
        return result
    _,fabric=bank(rgb,solid)
    # A notch along the outside silhouette can itself contain missing
    # cloth. Use the interior of a broad background region as the bank.
    clear=cv2.distanceTransform(exterior.astype('uint8'),cv2.DIST_L2,5)>.36*d
    if not clear.any():
        return result
    _,wall=bank(rgb,clear)
    n=int(np.count_nonzero(use))
    require(n<=32768,'too many cloth candidates')
    rows=np.nonzero(use)[0]
    packed=np.empty((n,6,3),np.uint8)
    packed[:,0]=rgb[use]
    packed[:,1]=fabric[use]
    packed[:,2]=rgb[rows,left[use]]
    packed[:,3]=rgb[rows,right[use]]
    packed[:,4]=wall[use]
    packed[:,5,0]=np.rint(span[use]*255/d)
    packed[:,5,1]=np.rint(rise[use]*255/d)
    packed[:,5,2]=255
    result[use]=vote(exe,packed)[:,0]
    # Anchor repairs in a gap with multiple nearly missing pixels.
    count,labels=cv2.connectedComponents((result>0).astype(np.uint8))
    deep=(a<=.25)&(result==255)
    votes=np.bincount(labels[deep],minlength=count)
    # Several small holes can share the same seam. Also admit a
    # neighbouring gap with substantial lost area and unambiguous banks.
    primary=(votes[labels]>=4)
    reach=max(1,int(round(d*.18)))
    vicinity=cv2.dilate(primary.astype('uint8'),np.ones((2*reach+1,)*2,'uint8'))
    touching=np.bincount(labels[vicinity>0],minlength=count)
    lost=np.bincount(labels.ravel(),weights=((1-a)*(result==255)).ravel(),minlength=count)
    connected=(touching>0)&(lost>=d*d*.002)
    result[~primary&~connected[labels]]=0
    require(np.count_nonzero(result)<=a.size//32,'uncertain cloth area')
    return result


def prepare(exe,source,view):
    with Image.open(source,formats=['PNG']) as im:
        rgb=np.asarray(im)
    model=view.model
    field=solve(exe,rgb,view.plate.alpha,model.head.rig['eyes'],model.head.rig['mouth'])
    info=dict(version='nex-cloth/1',pixels=int(np.count_nonzero(field)),
              full=int(np.count_nonzero(field==255)),sha256=hashlib.sha256(field.tobytes()).hexdigest())
    return Cloth(rgb,field) if info['pixels'] else None,info


class Cloth:
    def __init__(self,rgb,field):
        self.portrait=rgb.astype('f')/255
        self.albedo=self.portrait**2.2
        self.field=field.astype('f')/255

    def apply(self,view,k,dest,alpha,square):
        # Sample only the pinned collar. The projected shadow and rain
        # still vary at every tick. No division by alpha at transparent pixels.
        uv,normal,_=view.model.project(view.turns[k],view.motion[k])
        h=dest.shape[0]
        lookup=full(uv)[:h,square]-.5
        fraction=cv2.remap(self.field,lookup,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        area=alpha[:h,square]
        active=(fraction>0)&(area<1)
        if not active.any():
            return active,area
        yy,xx=np.nonzero(active)
        require((lookup[active]==np.stack((xx+square.start,yy),axis=-1)).all(),'moving garment')
        s=view.signals[k]
        light=light_frame(self.portrait,view.model.head,uv,normal,s)
        inside=interpolate(view.protect[...,None],(uv[...,0]-1)*.5,(uv[...,1]-1)*.5)
        support=full(inside)[...,0]
        shadow=1-smooth(light.mean(axis=2)/.11)
        light+=self.albedo*(shadow*support)[...,None]*np.array([.116,.089,.076],dtype='f')
        # A fully opaque patch sees only foreground rain. Interpolating
        # the two exposures also attenuates rear rain at partial coverage.
        if view.rain is not None:
            expose(light,view.rain[k],float(s[2]),np.ones_like(alpha))
        w=fraction[active,None]
        dest[active]=(1-w)*dest[active]+w*light[:h,square][active]
        return active,area+(1-area)*fraction
