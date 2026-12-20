"""Recover light passing between hair strands once in portrait coordinates."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image

from worker import require
from parallax import smooth

PROGRAM=Path(__file__).with_name('fiber.nex')


def fractions(exe,observed,dark,bright,confidence,mode='run'):
    n=len(confidence)
    require(0<n<=512*512 and all(a.shape==(n,3) for a in (observed,dark,bright)),'bad colour banks')
    packed=np.zeros((((n+255)//256)*256,4,3),dtype=np.uint8)
    packed[:n,0]=observed
    packed[:n,1]=dark
    packed[:n,2]=bright
    packed[:n,3,0]=confidence
    with tempfile.TemporaryDirectory() as td:
        Image.fromarray(packed.reshape(-1,1024,3)).save(Path(td)/'samples.png')
        subprocess.run([exe,mode,PROGRAM],cwd=td,check=True,timeout=60,
                       env=dict(os.environ,NEX_NO_UPDATE='1'),stdout=subprocess.PIPE)
        with Image.open(Path(td)/'fractions.png',formats=['PNG']) as im:
            require(im.size==(256,len(packed)//256) and im.mode=='RGB','invalid coverage')
            result=np.asarray(im).reshape(-1,3)[:n]
    require((result[:,:2].sum(1)<=255).all() and (result[:,2]<=confidence).all(),'invalid transmission')
    return result


def bank(rgb,mask):
    distance,labels=cv2.distanceTransformWithLabels((~mask).astype(np.uint8),cv2.DIST_L2,5,
                                                   labelType=cv2.DIST_LABEL_PIXEL)
    values=np.zeros((int(labels.max())+1,3),np.uint8)
    values[labels[mask]]=rgb[mask]
    return distance,values[labels]


def samples(rgb,alpha,eyes):
    # All coordinates refer to the unposed, undistorted portrait.
    (x0,y0),(x1,y1)=[eye[:2] for eye in eyes]
    d=x1-x0
    require(40<d<220 and rgb.shape==(512,512,3) and alpha.shape==(512,512),'invalid portrait')
    i,j=np.indices((512,512),dtype='f')+.5
    u=abs(j-(x0+x1)/2)/d
    v=(i-(y0+y1)/2)/d
    safe=np.maximum(smooth((u-1.56)/.13),smooth((-1.16-v)/.28))*smooth((1.49-v)/.20)
    lum=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
    spread=np.ptp(rgb,axis=2).astype('f')
    # A border-connected pale component or nearby exposed original
    # studio is necessary. A bright isolated streak is not enough.
    pale=(lum>=135)&(spread<58)&(safe>0)
    count,cc=cv2.connectedComponents(pale.astype(np.uint8),connectivity=8)
    outside=np.zeros(count,bool)
    outside[cc[(alpha<.015)|(i<1)]]=True
    outside[0]=False
    sky=outside[cc]
    shade=(alpha>.72)&(lum<99)&(safe>0)
    if not sky.any() or not shade.any():
        return None
    distance,dark=bank(rgb,shade)
    light,bright=bank(rgb,sky)
    # Use the lit side of each gap, not its dim antialiased edge.
    peak=cv2.dilate(lum,np.ones((21,21),np.uint8))
    boost=np.maximum(0,peak-cv2.cvtColor(bright,cv2.COLOR_RGB2GRAY).astype('f'))
    bright=np.minimum(255,bright+boost[...,None]).astype(np.uint8)
    # Protect light strands surrounded by shadow and saturated materials.
    support=cv2.blur(sky.astype('f'),(15,15))
    eligible=safe*smooth((lum-83)/63)*smooth((64-spread)/34)*smooth((41-light)/24)
    eligible*=smooth((55-distance)/29)*np.maximum(smooth(support/.32),smooth((lum-147)/55))
    eligible*=smooth((cv2.blur(lum,(7,7))-60)/56)
    # Preserve short, bright specular ridges over dark hair.
    relief=cv2.blur(abs(lum-cv2.GaussianBlur(lum,(0,0),1.75)),(5,5))
    eligible*=1-smooth((relief-13)/12)*smooth((1.35-u)/.35)
    # A flat pale studio may also be warm. Follow each top ray only
    # until it meets texture or a dark strand. Never continue into skin.
    cap=np.minimum.accumulate(smooth((5-relief)/3)*smooth((lum-98)/42),axis=0)
    cap*=smooth((-1.16-v)/.15)*smooth((75-i)/24)*smooth((64-distance)/28)
    neutral=smooth((112-spread)/32)
    if (alpha<.01).any():
        far,wall=bank(rgb,alpha<.01)
        difference=np.linalg.norm(wall.astype('f')-rgb,axis=2)
        other=smooth((55-difference)/35)*smooth((86-far)/30)
        neutral=np.maximum(neutral,other)
    cap*=neutral
    strength=np.rint(255*eligible).astype(np.uint8)
    use=(strength>0)&(alpha>.001)
    return use,dark[use],bright[use],strength[use],cap


def prepare(exe,source,alpha,eyes):
    with Image.open(source,formats=['PNG']) as im:
        rgb=np.asarray(im)
    field=np.zeros((512,512,2),np.uint8)
    args=samples(rgb,alpha,eyes)
    if args is not None:
        use,dark,bright,vote,cap=args
        if use.any():
            field[use]=fractions(exe,rgb[use],dark,bright,vote)[:,:2]
        clear=np.where(alpha>0,np.rint(255*cap),0).astype(np.uint8)
        more=clear>field[:,:,0]
        field[more,0]=clear[more]
        field[more,1]=0
    active=int(np.count_nonzero(field.any(2)))
    require(active<=512*512//14,'uncertain hair support')
    return field.astype('f')/255,dict(version='nex-fiber/1',pixels=active,
                                     sha256=hashlib.sha256(field.tobytes()).hexdigest())


def transmit(dest,base,opacity,field,rain=0):
    # Recover the premultiplied foreground before the change. The two
    # coefficients separate transmitted light and residual studio energy.
    transmission=field[:,:,0]
    loss=field[:,:,1]
    active=(opacity>0)&((transmission+loss)>0)
    if active.any():
        a=opacity[active,None]
        t=transmission[active,None]
        sky=base[active]
        old=dest[active]
        weather=rain if np.isscalar(rain) else rain[active]
        foreground=np.maximum(old-weather-(1-a)*sky,0)
        dest[active]=old+a*t*sky-(t+loss[active,None])*foreground
        opacity[active]*=1-transmission[active]
    return active
