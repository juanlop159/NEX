"""Two projections share geometry. Transfer material chroma while retaining the source structure."""
import numpy as np
from material import Player,smooth,require
from prism_surface import Portrait
from nocturne import full


def aperture(uv,rig):
    x,y=np.moveaxis(uv,-1,0)
    stop=np.zeros(x.shape,dtype='f')
    for cx,cy,r,h,t in rig['eyes']:
        u=((x-cx)*np.cos(t)+(y-cy)*np.sin(t))/r
        v=((y-cy)*np.cos(t)-(x-cx)*np.sin(t))/h
        stop=np.maximum(stop,smooth((1.53-np.hypot(u,v*.67))/.47))
    return full(stop[...,None])[...,0]


def fuse(base,fresh,eyes):
    import cv2
    require(base.shape==fresh.shape==(*eyes.shape,3),'mismatched views')
    a,b=base.astype('f'),fresh.astype('f')
    # Decompose the difference, rather than blurring either image. Fixed
    # points survive exactly. Protect cheek geometry and the lip contour.
    dy=(b-a)@np.array([.24,.66,.10],dtype='f')
    mid=cv2.GaussianBlur(dy,(0,0),1.28)
    low=cv2.GaussianBlur(dy,(0,0),6.3)
    # Discard the learned changes in expression while allowing relighting.
    delta=.27*(dy-mid)+.085*(mid-low)+.26*low
    chroma=(b-a)-dy[...,None]
    # Gross chromatic outliers and large luminance discontinuities
    # can be baked into the original skin. Prefer the second material
    # there, with a continuous weight in a small optical neighbourhood.
    saturation=np.max(np.abs(chroma),axis=2)
    chroma_error=cv2.GaussianBlur(saturation,(0,0),2.3)
    risk=smooth((chroma_error-8)/18)
    delta+=(dy-delta)*(.18+.65*risk)
    face=a+delta[...,None]+(.89+.11*risk[...,None])*chroma
    out=face+eyes[...,None]*(b-face)
    return np.clip(np.rint(out),0,255).astype('uint8')


def facial_support(uv,rig):
    # Evaluate in resting material space after projection, including the
    # original mouth opening, lip perimeter, and allowance for a smile.
    # Keep the jaw, hair, garment and ears outside the corrected material.
    x,y=np.moveaxis(full(uv),-1,0)
    left,right=rig['eyes']
    dx,dy=right[0]-left[0],right[1]-left[1]
    span2=dx*dx+dy*dy
    h=x-.5*(left[0]+right[0])
    v=y-.5*(left[1]+right[1])
    u=(dx*h+dy*v)/span2
    w=(dx*v-dy*h)/span2
    head=smooth((1.04-np.hypot(u,(w-.12)*.78))/.27)
    cx,cy,r,t=rig['mouth']
    a=((x-cx)*np.cos(t)+(y-cy)*np.sin(t))/r
    b=((y-cy)*np.cos(t)-(x-cx)*np.sin(t))/r
    safe=smooth((np.hypot(a/1.22,b/.62)-1)/.44)
    return head*safe


class Preserve(Portrait):
    def __init__(self,nex,assets,prepare,calibration,rows,original):
        super().__init__(nex,assets,prepare,calibration,rows)
        self.base=Player(nex,*original,prepare)

    def draw(self,row,mode,tail):
        proposed,stats=super().draw(row,mode,tail)
        base,_=self.base.draw(row,mode,tail)
        require(np.array_equal(self.mesh.uv,self.base.mesh.uv),'different projection')
        fixed=fuse(base,proposed,aperture(self.mesh.uv,self.rig))
        weight=facial_support(self.mesh.uv,self.rig)
        mixed=np.rint(base+weight[...,None]*(fixed.astype('f')-base)).astype('uint8')
        lock=weight==0
        require(lock.any() and np.array_equal(mixed[lock],base[lock]),'expression lock failed')
        stats.update(protected_px=int(lock.sum()),changed_px=int(np.any(mixed!=base,axis=2).sum()))
        return mixed,stats
