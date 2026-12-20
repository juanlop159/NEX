"""Register two neural mouth surfaces, then uncover the original teeth on cue."""
import hashlib
import shutil
import subprocess

import numpy as np
from PIL import Image

from articulation import interpolate
from attention import coordinates
from counterpose import CLOCK,FILES,load
from parallax import smooth
from render import vector
from worker import require


def phrasing(exe,spec,mode='run'):
    n=spec['intervals']
    cues=spec['cues']
    require(spec['fps']==20 and n in (160,280) and 1<=len(cues)<=n//40 and
            all(len(c)==9 for c in cues),'invalid lip clock')
    args=[n,len(cues),*sum([c[:4]+[c[7],c[4],c[6]] for c in cues],[])]
    raw=subprocess.check_output([exe,mode,CLOCK,*map(str,args)],timeout=20)
    t,pull=(vector(row,n) for row in raw.splitlines())
    require(np.all((0<=t)&(t<=1)) and t[0]==0,'invalid lip motion')
    require(np.max(abs(pull))<=1 and not (pull*t).any(),'invalid lip tension')
    return t,pull


def landmarks(actor,rest,mouth):
    # Inspect in the rest frame, along the local axes of the lips. Fit
    # corners from dark folds and the aperture from a pale central band.
    x,y,r,theta=mouth
    c,s=np.cos(theta),np.sin(theta)
    v,u=np.mgrid[-.5:.98:75j,-1.4:1.4:113j].astype('f')
    def measure(path):
        with Image.open(path,formats=['PNG']) as photo:
            pixels=np.asarray(photo,dtype='f')
        strip=interpolate(pixels,x+(u*c-v*s)*r-.5,y+(u*s+v*c)*r-.5)
        lum=strip.mean(axis=-1)
        filtered=(lum*2+np.roll(lum,1,1)+np.roll(lum,-1,1))*.25
        pairs=[]
        for side in (-1,1):
            region=(side*u>=.72)&(side*u<=1.23)&(v>=-.24)&(v<=.70)
            idx=np.unravel_index(np.where(region,filtered,np.inf).argmin(),v.shape)
            pairs.append([float(u[idx]),float(v[idx])])
        return strip,filtered,pairs
    rgb,_,corners=measure(actor)
    _,gray,shut=measure(rest)
    center=abs(u[0])<.28
    seam=np.median(gray[:,center],axis=1)
    contact=float(v[np.argmin(np.where((v[:,0]>=-.08)&(v[:,0]<=.66),seam,np.inf)),0])
    teeth=(rgb.min(axis=2)>=155)&(np.ptp(rgb,axis=2)<=60)
    rows=(teeth[:,center].mean(axis=1)>=.65)&(v[:,0]>-.10)&(v[:,0]<.84)
    bounds=np.flatnonzero(np.diff(np.r_[False,rows,False]))
    runs=list(zip(bounds[::2],bounds[1::2]))
    require(runs,'no registered central opening')
    start,end=max(runs,key=lambda pair:pair[1]-pair[0])
    top,bottom=float(v[start,0]),float(v[end-1,0])
    require(.08<bottom-top<.88,'unsupported aperture')
    return dict(rest=shut,open=corners,seam=contact,top=top,bottom=bottom)


class Contact:
    def __init__(self,exe,folder,actor,face,spec,copy_to=None):
        self.z,self.stamp=load(exe,folder,actor,face)
        self.amount,self.pull=phrasing(exe,spec)
        self.geometry=landmarks(actor/'subject.png',folder/'rest.png',face['rig']['mouth'])
        self.info=dict(version='nex-contact/1',key=self.stamp,geometry=self.geometry,
                       trajectory=hashlib.sha256(np.stack([self.amount,self.pull]).astype('<f8').tobytes()).hexdigest())
        if copy_to is not None:
            copy_to.mkdir()
            for name in FILES:
                shutil.copyfile(folder/name,copy_to/name)
            require(load(exe,copy_to,actor,face)[1]==self.stamp,'key changed during copy')

    def apply(self,k,features,uv,local,rig,pose,field,rest):
        p=float(self.amount[k])
        if p==1:
            return
        cx,cy,r,t=rig['mouth']
        c,s=np.cos(t),np.sin(t)
        x,y=np.moveaxis(uv,-1,0)
        near=(abs(x-cx)<2.15*r)&(abs(y-cy)<1.95*r)
        # Constrain support in projected head coordinates, independently
        # of the secondary smile motion and the decoder's receptive field.
        # When the smile lifts each corner the original vermilion border
        # moves up too. Advance the feather on the flanks only, maintaining
        # the same exclusion zone underneath the nostrils.
        flank=smooth((abs(x[near]-cx)/r-.26)/.46)*(.65+.35*smooth(abs(float(pose[3]))/.28))
        anatomical=smooth(((y[near]-cy)/r+.24+.105*flank)/(.19-.106*flank))
        X,Y,*_=coordinates(local[...,0][near],local[...,1][near],rig,pose)
        u=((X-cx)*c+(Y-cy)*s)/r
        v=((Y-cy)*c-(X-cx)*s)/r
        # Leave nostrils and the silhouette on the original head. Taper
        # through the cheeks instead of changing a rectangular feature patch.
        rim=anatomical*smooth((1.76-abs(u))/.48)*smooth((1.22-v)/.36)
        data=self.geometry
        closed,opened=(np.asarray(data[key],dtype='f') for key in ('rest','open'))
        side=(u>0).astype(int)
        a,b=closed[side],opened[side]
        width=(1-p)*a[:,0]+p*b[:,0]
        radial=np.minimum(1,abs(u/width))
        bend=radial**2
        seal=data['seam']+(a[:,1]-data['seam'])*bend
        upper=data['top']+(b[:,1]-data['top'])*bend
        lower=data['bottom']+(b[:,1]-data['bottom'])*bend
        high=seal+p*(upper-seal)
        low=seal+p*(lower-seal)
        # Register the two folds independently. Interior points sample
        # the exposed tooth plane, never a second transparent row of teeth.
        within=np.clip((v-high)/np.maximum(low-high,.001),0,1)
        fold=high+(low-high)*within
        open_fold=upper+(lower-upper)*within
        falloff=np.exp(-2.4*(v-fold)**2-3.2*np.maximum(0,abs(u)-abs(width))**2)
        def sample(edge,lip,src):
            du=(edge[:,0]-width)*radial*falloff
            dv=(lip-fold)*falloff
            return interpolate(src,(X+r*(c*du-s*dv)-1)*.5,(Y+r*(s*du+c*dv)-1)*.5)
        tension=float(self.pull[k])
        if tension:
            # Draw one corner in while the other holds. The motion is
            # anchored to the contact points rather than the image border.
            delta=u-a[:,0]
            muscle=np.exp(-3.5*delta**2-5*(v-seal)**2)
            active=muscle*(u*tension>0)*smooth(abs(u)/.55)
            X+=r*active*(.083*tension*c+.056*abs(tension)*s)
            Y+=r*active*(.083*tension*s-.056*abs(tension)*c)
        still=sample(a,seal,rest)
        if p:
            smile=sample(b,open_fold,field)
            reveal=smooth(np.minimum(v-high,low-v)/.06)*smooth((1-radial)/.22)
            active=p+(1-p)*reveal
            still+=(smile-still)*active[:,None]
        features[near]+=rim[:,None]*(still-features[near])


def confine(reference,edited,lookup,mouth):
    """Feather in linear light, leaving the rest of the shot bit-exact."""
    cx,cy,r,t=mouth
    x,y=lookup.transpose(2,0,1)
    region=(abs(x-cx)<1.65*r)&(y>cy-.42*r)&(y<cy+1.40*r)
    dx=(x[region]-cx)/r
    dy=(y[region]-cy)/r
    c,s=np.cos(t),np.sin(t)
    u=dx*c+dy*s
    v=dy*c-dx*s
    # The corners rise into the cheeks. Keep the upper bound lower in
    # the centre to exclude the nostrils even on an oblique smile.
    outer=smooth((1.65-abs(dx))/.24)*smooth((1.40-dy)/.26)*smooth((dy+.42)/.12)
    arch=.25+.14*smooth((abs(u)-.30)/.49)
    blend=outer*smooth((v+arch)/.105)*smooth((1.62-abs(u))/.25)
    old=reference[region]
    reference[region]=np.where(blend[:,None]>=1,edited[region],
                               old+blend[:,None]*(edited[region]-old))
