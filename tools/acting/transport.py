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


class Volume:
    def __init__(self,head,protect,path):
        a,b=head.rig['eyes']
        mx,my=head.rig['mouth'][:2]
        d=b[0]-a[0]
        self.head,self.d=head,d
        u=(head.x-.5*(a[0]+b[0]))/d
        v=(head.y-.5*(a[1]+b[1]))/d
        lip=(head.y-my)/d
        # The silhouette is a conservative support, not a hair segmentation.
        weight=head.weight
        depth=head.depth
        # Keep the pivot nearer the face. The same yaw still rotates normals
        # and nose relief. Extend the brow depth over the crown, then release
        # the centre of the jaw into the stationary collar.
        depth=depth-.69*d*weight
        band=np.exp(-.5*((v+.25)/.12)**2)
        crown=(depth*band).sum(0)/np.maximum(band.sum(0),1.e-5)
        crown=cv2.GaussianBlur(crown[None,:],(0,1),d*.07)
        cap=smooth((-v-.21)/.62)
        depth=depth+cap*(crown*protect-depth)
        neck=1-smooth((lip-.59)/.54)
        chin=1-smooth((np.abs((head.x-mx)/d)-.40)/.66)
        anchor=neck*(1-smooth((lip-.08)/.58)*(1-chin))
        weight=weight*anchor
        depth=depth*anchor
        self.z=depth
        self.offset=(head.x-head.pivot)*weight
        self.fiber=guides(path,u,v,d)*protect
        t=smooth((v+1.35)/2.33)*3
        self.shape=np.stack([self.fiber*d*np.maximum(0,1-abs(t-i)) for i in (1,2,3)],axis=0)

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
        return dict(field=digest.hexdigest(),motion=motion.tolist(),peak_bend_px=peak,
                    guide_cells=int((self.fiber>.5).sum()),minimum=minimum,maximum=maximum)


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
