"""Material-local final pass. Keep alpha, background, performance and audio fixed."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from panorama import require,rgb8,vector
from parallax import smooth

PROGRAM=Path(__file__).with_suffix('.nex')


def arcs(exe,g,clock,mode='run'):
    data=[[g['top'],g['bottom'],g['seam']],sum(g['rest'],[]),sum(g['open'],[]),list(map(float,clock))]
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder)/'aperture.json').write_text(json.dumps(data,allow_nan=False))
        rows=subprocess.check_output([exe,mode,PROGRAM],cwd=folder,timeout=60).splitlines()
    table=np.stack([vector(row,7) for row in rows])
    require(len(table)==len(clock) and np.isfinite(table).all() and (table[:,0]<=table[:,1]).all()
            and (table[:,2]<0).all() and (table[:,4]>0).all()
            and (abs(table[:,6]-.165)<=.1650001).all(),'invalid material clock')
    return table


def enamel(pixels,u,v,arc):
    top,bottom,lx,ly,rx,ry,gain=arc
    bend=(u/np.where(u<0,lx,rx))**2
    corner=np.where(u<0,ly,ry)
    upper=top+(corner-top)*bend
    lower=bottom+(corner-bottom)*bend
    # Require light on both green and blue channels. The broad red band
    # of the lip and the darker line of contact must retain their colour.
    r,g,b=pixels.astype('f').T
    pale=smooth((np.minimum(g,b)-68)/16)*smooth((42-(r-g))/9)
    inside=smooth(np.minimum(v-upper,lower-v)/.05)*smooth((.9-bend)/.29)
    amount=gain*inside*pale
    linear=(pixels.astype('f')/255)**2.2
    neutral=(linear*np.array([.2126,.7152,.0722],'f')).sum(1)
    return rgb8((linear+(neutral[:,None]-linear)*amount[:,None])**(1/2.2))


def strands(rgb,opacity,field,base):
    # The two-pixel band follows the *transmitted* edge. Restrict it to
    # estimated studio contamination with opaque hair on the other side.
    inside=(opacity>.35).astype('uint8')
    edge=cv2.distanceTransform(inside,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    loss=field[...,1]
    y,x=np.nonzero((edge>0)&(edge<=2)&(loss>.015))
    if not len(y):
        return
    lum=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    inner=cv2.erode(np.where(opacity>.90,lum,255).astype('uint8'),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))[y,x].astype('f')
    old=rgb[y,x].astype('f')
    background=255*np.maximum(base[y,x],0)**(1/2.2)
    floor=np.maximum(inner,background.mean(1))
    excess=lum[y,x].astype('f')-floor
    narrow=smooth((loss[y,x]-.015)/.14)*smooth((34-np.ptp(old,axis=1))/20)
    amount=np.rint(5*narrow*smooth((excess-3)/12))
    rgb[y,x]=np.maximum(0,old-amount[:,None]).astype('uint8')


class Finish:
    def __init__(self,view):
        self.clock=None
        self.info=dict(version='nex-finish/1',enamel=None,edge_px=2)
        if view.contact is not None:
            self.clock=arcs(view.exe,view.contact.geometry,view.contact.amount)
            self.info['enamel']=hashlib.sha256(self.clock.astype('<f8').tobytes()).hexdigest()

    def apply(self,view,k,rgb,opacity,field,base,lookup):
        strands(rgb,opacity,field,base)
        if self.clock is None or not self.clock[k,6]:
            return
        from attention import coordinates
        from gesture import displacement
        rig=view.optical
        cx,cy,r,t=rig['mouth']
        x,y=lookup.transpose(2,0,1)
        selected=(abs(x-cx)<1.6*r)&(abs(y-cy)<1.4*r)&(opacity>.98)
        act=view.acting
        local=displacement(lookup[selected],rig,act.offsets,act.packets[k])
        X,Y,*_=coordinates(local[:,0],local[:,1],rig,act.gazes[k])
        c,s=np.cos(t),np.sin(t)
        u=((X-cx)*c+(Y-cy)*s)/r
        v=((Y-cy)*c-(X-cx)*s)/r
        rgb[selected]=enamel(rgb[selected],u,v,self.clock[k])
