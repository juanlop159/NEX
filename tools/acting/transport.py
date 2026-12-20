"""Head-relative transport in the neutral actor plane before neural decoding."""
from pathlib import Path
import hashlib
import json
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image

from parallax import smooth
from render import vector
from worker import require

PROGRAM=Path(__file__).with_name('inertia.nex')


def response(nex,turns,mode='run'):
    with tempfile.TemporaryDirectory() as d:
        (Path(d)/'turns.json').write_text(json.dumps(list(turns),allow_nan=False))
        out=subprocess.check_output([nex,mode,PROGRAM],cwd=d,timeout=30)
    z=np.stack([vector(line,3) for line in out.splitlines()])
    require(z.shape==(len(turns),3) and np.isfinite(z).all() and
            (np.abs(z)<=.064).all() and not z[[0,-1]].any(),'invalid hair trajectory')
    return z


def blur(x,sigma):
    return cv2.GaussianBlur(x,(0,0),sigma,borderType=cv2.BORDER_REPLICATE)


def guides(path,u,v,d):
    # Structure tensor of the neutral portrait. Concentrated, fine directional
    # detail away from the central features is evidence for a movable lock.
    with Image.open(path,formats=['PNG']) as im:
        require(im.size==(512,512),'portrait size')
        src=np.asarray(im.convert('L'),dtype='f')
    dy,dx=np.gradient(src)
    xx,xy,yy=[blur(m,d*.044)[::2,::2] for m in (dx*dx,dx*dy,dy*dy)]
    energy=xx+yy
    coherence=np.hypot(xx-yy,2*xy)/(energy+1)
    local=smooth((coherence-.18)/.54)*smooth((energy-6)/42)
    # Ignore a single high-contrast contour with flat neighbourhoods.
    dark=blur(src,d*.053)[::2,::2]
    detail=blur(np.abs(src-blur(src,1.5)),d*.042)[::2,::2]
    local*=smooth((detail-1.1)/2.8)*(.3+.7*smooth((180-dark)/96))
    band=smooth((abs(u)-.78)/.25)*smooth((1.45-abs(u))/.29)
    scalp=smooth((-v-.43)/.46)*smooth((1.44-abs(u))/.42)
    envelope=np.maximum(band,scalp)*smooth((1.40-v)/.66)*smooth((v+1.84)/.59)
    # Use a neighbourhood rather than a per-pixel displacement.
    confidence=blur(local*envelope,.068*d)
    return (envelope*smooth(confidence/.46)).astype('f')


def cascade(nex,turns,mode='run'):
    program=PROGRAM.with_name('cascade.nex')
    with tempfile.TemporaryDirectory() as d:
        (Path(d)/'turns.json').write_text(json.dumps(list(turns),allow_nan=False))
        raw=subprocess.check_output([nex,mode,program],cwd=d,timeout=30)
    a=np.stack([vector(row,2) for row in raw.splitlines()])
    require(a.shape==(len(turns),2) and np.isfinite(a).all() and
            np.abs(a).max()<=.064 and not a[[0,-1]].any(),'invalid outer guide')
    return a


def locks(x,y,u,v,d,alpha):
    # Foreground evidence must start at the side of the head. A wide coat
    # below an otherwise narrow haircut is not a reason to animate it.
    require(alpha.shape==(512,512) and np.isfinite(alpha).all() and
            alpha.min()>=0 and alpha.max()<=1,'invalid hair support')
    near=blur(alpha[::2,::2],.054*d)
    outer=smooth((near-.025)/.38)*smooth((abs(u)-1.42)/.42)
    outer*=smooth((np.minimum(x,512-x)-2)/32)
    for side in (-1,1):
        area=(side*u>1.54)&(side*u<2.03)&(v>-.1)&(v<.83)
        mass=float(near[area].mean()) if area.any() else 0.
        # Only continue if the silhouette reaches the temples on this side.
        outer[side*u>0]*=float(smooth((mass-.12)/.23))
    # Reject detached regions even when the hairstyle is wide at the
    # temples. Do not connect via the face, neck or bottom of the image.
    support=(alpha[::2,::2]>.35)&(abs(u)>1.42)&(v>-.42)&(v<2.48)
    n,labels=cv2.connectedComponents(support.astype('uint8'),connectivity=8)
    seeds=labels[(v>-.1)&(v<.83)&(outer>.1)]
    live=np.bincount(seeds,minlength=n)>=.0075*d*d
    live[0]=False
    if not live.any():
        return np.zeros((2,*x.shape),dtype='f')
    # Restore the soft fringe at the connected edges without reviving
    # a distant garment. Distance is in half-resolution grid cells.
    radius=cv2.distanceTransform((~live[labels]).astype('uint8'),cv2.DIST_L2,5)
    outer*=smooth((.105*d-radius)/(.045*d))
    root=outer*smooth((v+.42)/.90)
    end=smooth((v-1.15)/.68)
    fall=smooth((2.48-v)/.44)*smooth((453-y)/22)
    return np.stack((root*(1-end),root*end*.49*fall)).astype('f')


def trajectory(nex,head,protect,portrait,turns,alpha=None):
    model=Volume(head,protect,portrait)
    motion=response(nex,turns)
    model.extension=None
    if alpha is not None:
        a,b=head.rig['eyes']
        u=(head.x-.5*(a[0]+b[0]))/model.d
        v=(head.y-.5*(a[1]+b[1]))/model.d
        bands=locks(head.x,head.y,u,v,model.d,alpha)
        model.extension=dict(version='nex-cascade/1',cells=[int((f>.01).sum()) for f in bands])
        if model.extension['cells'][0]:
            model.shape=np.concatenate((model.shape,model.d*bands))
            motion=np.column_stack((motion,cascade(nex,turns)))
    return model,motion[:-1]


class Volume:
    def __init__(self,head,protect,path):
        a,b=head.rig['eyes']
        my=head.rig['mouth'][1]
        d=b[0]-a[0]
        self.head,self.d=head,d
        u=(head.x-.5*(a[0]+b[0]))/d
        v=(head.y-.5*(a[1]+b[1]))/d
        lip=(head.y-my)/d
        # The silhouette is a conservative support, not a hair segmentation.
        weight=head.weight
        depth=head.depth
        # Preserve the original relief between the eyes, nose and lips.
        # Redistribute lateral strain by smoothing the outer scalp in the
        # neutral frame. Fade at the temples and pin the collar.
        neck=1-smooth((lip-.54)/.58)
        taper=smooth((abs(u)-.75)/.32)*smooth((1.77-abs(u))/.36)
        def sides(field):
            mean=cv2.GaussianBlur(field,(0,1),d*.082)
            return (field+taper*(mean-field))*neck
        self.z=sides(depth)
        self.offset=sides((head.x-head.pivot)*weight)
        self.fiber=guides(path,u,v,d)*protect*neck
        t=smooth((v+1.35)/2.33)*3
        self.shape=np.stack([self.fiber*(.85*d)*np.maximum(0,1-abs(t-i)) for i in (1,2,3)],axis=0)

    def delta(self,yaw,lag):
        theta=np.deg2rad(float(yaw))
        move=(float(np.cos(theta))-1)*self.offset+float(np.sin(theta))*self.z
        return move+(self.shape*np.asarray(lag,'f')[:,None,None]).sum(0)

    def audit(self,turns,motion):
        # Audit every phase before decoding, even for a single preview.
        minimum=maximum=1.
        peak=0.
        for yaw,lag in zip(turns,motion,strict=True):
            move=self.delta(yaw,lag)
            slope=np.diff(self.head.x+move,axis=1)*.5
            require(np.isfinite(slope).all() and slope.min()>.12,'folded hair or jaw')
            minimum=min(minimum,float(slope.min()))
            maximum=max(maximum,float(slope.max()))
            bend=(self.shape*lag.astype('f')[:,None,None]).sum(0)
            peak=max(peak,float(abs(bend).max()))
        digest=hashlib.sha256()
        for f in (self.z,self.offset,self.shape):
            digest.update(f.tobytes())
        report=dict(field=digest.hexdigest(),motion=motion.tolist(),peak_bend_px=peak,
                    guide_cells=int((self.fiber>.5).sum()),minimum=minimum,maximum=maximum)
        if getattr(self,"extension",None) is not None:
            report["cascade"]=self.extension
        return report

    def project(self,yaw,lag):
        head=self.head
        theta=np.deg2rad(float(yaw))
        c,s=float(np.cos(theta)),float(np.sin(theta))
        screen=head.x+self.delta(yaw,lag)
        step=float(np.diff(screen,axis=1).min()*.5)
        require(step>.12,'folded hair or jaw')
        src=np.stack([np.interp(head.x[0],p,head.x[0]) for p in screen]).astype('f')
        nx,ny,nz=np.moveaxis(head.normal,-1,0)
        normal=np.stack([nx*c+nz*s,ny,c*nz-s*nx],axis=-1)
        return np.stack([src,head.y],axis=-1),normal,step
