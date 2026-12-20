"""Directional bounce light for the registered actor in a wide edit."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image

from panorama import full,require,rgb8,vector

PROGRAM=Path(__file__).with_suffix('.nex')


def coefficients(exe,side,rows,mode='run'):
    with tempfile.TemporaryDirectory() as td:
        (Path(td)/'ambient.json').write_text(json.dumps([side,rows],allow_nan=False))
        lines=subprocess.check_output([exe,mode,PROGRAM],cwd=td,timeout=60).splitlines()
    values=np.stack([vector(row,30) for row in lines])
    require(len(values)==len(rows) and np.isfinite(values).all()
            and np.max(np.abs(values))<=.5,'bad ambient polynomial')
    return values.reshape(-1,3,10)


def evaluate(coeff,normal):
    x,y,z=np.moveaxis(normal,-1,0)
    # Horner form. All three colour channels share the same normals.
    planes=[]
    for a,b,c,d,e,f,g,h,i,j in coeff:
        planes.append(a+x*(b+x*e+y*h+z*i)+y*(c+y*f+z*j)+z*(d+z*g))
    return np.stack(planes,axis=-1)


def sample(base,side):
    # Use only the projected set on the unobstructed side. The lamp,
    # stage and their moving reflections contribute before weather.
    grid=cv2.resize(wall(base,side),(4,4),interpolation=cv2.INTER_AREA)
    return np.clip(grid,0,1).ravel().tolist()


def wall(base,side):
    return base[:,512:] if side==1 else base[:,:384][:,::-1]


def ramp(t):
    t=np.clip(t,0,1)
    return t*t*(3-2*t)


def corneas(surface,lookup,apertures,centres,row,side,base,tracking=None,lit=None,pupil=None):
    """Return extra reflected radiance only through a visible iris."""
    result=np.zeros_like(surface)
    if row[8]>=.86:
        return result
    patch=cv2.resize(wall(base,side),(24,24),interpolation=cv2.INTER_AREA)
    az,el=np.deg2rad(row[:2])
    for i,((x,y,w,h,roll),(ix,iy,r)) in enumerate(zip(apertures,centres,strict=True)):
        yy,xx=np.nonzero((abs(lookup[...,0]-x)<1.35*w)&(abs(lookup[...,1]-y)<1.25*h))
        X,Y=lookup[yy,xx].T
        c,s=np.cos(roll),np.sin(roll)
        u,v=(X-x)*c+(Y-y)*s,(Y-y)*c-(X-x)*s
        lid=h*np.maximum(0,1-(u/w)**2)
        top=-lid*(1-.21*row[5]-1.85*row[8])
        bottom=lid*(1-.47*row[5]-.08*row[6])
        visible=ramp((v-top)/1.6)*ramp((bottom-v)/1.8)*(1-ramp((row[8]-.48)/.38))
        if tracking is None:
            du,dv=1.14*r*np.sin([az,el])
            ax=(X-ix-c*du+s*dv)/(r*np.cos(az))
            ay=(Y-iy-s*du-c*dv)/(r*np.cos(el))
        else:
            dx,dy,rx,ry=tracking[i,:4]
            ax=(X-ix-dx)/rx
            ay=(Y-iy-dy)/ry
            # A soft return on the exposed material. Exclude the pupil,
            # retain the dark limbus and protect the existing key glint.
            distance=np.hypot(ax,ay)
            outer=ramp((distance-pupil)/.16)
            value=lit[yy,xx]
            keep=ramp((.32-value.max(1))/.19)
            upper=ramp((v-top)/3.6)
            spill=visible*outer*keep*(.48+.52*upper)
            result[yy,xx]=value*spill[:,None]*tracking[i,4:]
        visible*=ramp((1.04-np.hypot(ax,ay))/.18)
        # A spherical cap sharing the 1.43 iris-radius calibration of light.nex.
        # Reflect the orthographic viewing ray and intersect the bounce wall.
        nx,ny=ax/1.43,ay/1.43
        nz=np.sqrt(np.maximum(0,1-nx*nx-ny*ny))
        dz=2*nz*nz-1
        scale=1.16*nz/np.maximum(.1,dz)
        tx=(side*nx*scale-.245)/1.08
        ty=(ny*scale+1.13)/1.76
        visible*=ramp(dz/.18)*ramp(8*tx)*ramp(8*(1-tx))*ramp(8*ty)*ramp(8*(1-ty))
        coords=(np.stack((tx,ty),axis=1)*24-.5).astype('f')
        light=cv2.remap(patch,coords[:,None,:],None,cv2.INTER_LINEAR)[:,0]
        # Keep the original key and add only the wall contribution.
        result[yy,xx]+=.065*visible[:,None]*np.minimum(1,light)*(1-np.clip(surface[yy,xx],0,1))
    return result


def fringe(rgb,alpha,rig):
    """Find pale studio spill close to a darker, stationary garment."""
    a,b=rig['eyes']
    d=b[0]-a[0]
    y,x=np.indices(alpha.shape,dtype='f')
    below=ramp(((y-rig['mouth'][1])/d-.58)/.32)
    lateral=ramp((abs(x-(a[0]+b[0])*.5)/d-1.07)/.38)
    light=rgb.mean(2,dtype='f')
    neutral=ramp((52-np.ptp(rgb.astype('f'),axis=2))/32)
    outside=(alpha<.025)&(light>170)&(neutral>.75)
    if not outside.any():
        return None
    reach=cv2.distanceTransform((~outside).astype('uint8'),cv2.DIST_L2,5)
    # Project to a nearby dark bank inside the matte, never to face or hair.
    interior=(reach>.14*d)&(alpha>.95)&(below>.9)&(light<170)
    if not interior.any():
        return None
    distance,labels=cv2.distanceTransformWithLabels((~interior).astype('uint8'),cv2.DIST_L2,5,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
    bank=np.zeros((int(labels.max())+1,2),int)
    bank[labels[interior]]=np.stack(np.nonzero(interior),axis=1)
    i,j=bank[labels].transpose(2,0,1)
    # Suppress a smooth band of unwanted illumination. Estimating each
    # thread separately would transfer texture noise into the gain map.
    sigma=d*.024
    # Estimate inside the matte only. A white wall next to a perfectly
    # uniform dark coat is not by itself evidence of a contaminated edge.
    local=cv2.GaussianBlur(light*alpha,(0,0),sigma)/np.maximum(
        cv2.GaussianBlur(alpha,(0,0),sigma),1e-6)
    bank_light=cv2.GaussianBlur(light[i,j],(0,0),sigma)
    pale=ramp((local-bank_light+4)/30)*ramp((local-108)/48)
    weight=below*lateral*neutral*pale
    weight*=ramp((.21*d-reach)/(.10*d))*ramp((.40*d-distance)/(.16*d))
    weight=cv2.GaussianBlur(weight,(0,0),sigma)*ramp(alpha/.075)*neutral*below*lateral
    yy,xx=np.nonzero(weight>.001)
    require(len(yy)<alpha.size//15,'uncertain studio spill')
    return yy,xx,i[yy,xx],j[yy,xx],weight[yy,xx]


def suppress(surface,alpha,guard,lookup):
    if guard is None:
        return
    y,x,i,j,w=guard
    lum=cv2.blur(surface.mean(2),(3,3))
    limit=(lum[i,j]*1.25+.003)*np.maximum(.5,alpha[y,x])
    correction=np.zeros_like(lum)
    correction[y,x]=w*(1-np.minimum(1,limit/np.maximum(lum[y,x],1e-6)))
    # Extend the estimate to fractional edge samples without a jagged
    # dark outline. The weight remains zero on the unassociated plate.
    field=cv2.GaussianBlur(cv2.dilate(correction,np.ones((3,3),'uint8')),(0,0),1.1)
    pinned=(abs(lookup[y,x,0]-x-.5)<.001)&(abs(lookup[i,j,0]-j-.5)<.001)
    surface[y,x]*=(1-.91*field[y,x]*pinned)[:,None]


def soften_highlights(rgb,lookup,eyes,side,energy,alpha,transmitted):
    # Baked-in studio light can read as an emissive surface on the far
    # shoulder or outer ear. Limit only broad highlights there. A constant
    # code-value offset across the weave preserves local contrast.
    a,b=eyes
    u=-side*(lookup[...,0]-(a[0]+b[0])*.5)/(b[0]-a[0])
    start=max(.855,.50+1.35*max(a[2],b[2])/(b[0]-a[0]))
    far=ramp((u-start)/.32)
    distance=np.clip((.076-energy)/.046,0.,1.)
    exposure=.010+.079*distance*distance*(3-2*distance)
    material=np.maximum(0,rgb-transmitted)
    code=material**(1/2.2)
    value=cv2.GaussianBlur(code.mean(2),(0,0),3.0)
    weight=far*ramp((value-.175)/.255)*ramp((alpha-.35)/.55)
    # Apply a local exposure to chromatic material and preserve the colour
    # of any rain layer. Never subtract light from the unassociated set.
    amount=exposure*weight/np.maximum(code.mean(2),.17)
    rgb-=material*(1-(1-amount[...,None])**2.2)


class Ambient:
    def __init__(self,lens):
        view=lens.view
        side=1 if lens.x<=0 else -1
        require(lens.x<=0 or lens.x>=384,'need an open side for ambient light')
        # Precompute the entire light clock even for one still. Use identical
        # phase and cache keys when resuming a film from isolated previews.
        rows=[sample(lens.background(k)[0],side) for k in range(view.n)]
        unique=list(dict.fromkeys(map(tuple,rows)))
        coefficients_by_row=coefficients(view.exe,side,unique)
        lookup=dict(zip(unique,coefficients_by_row,strict=True))
        series=np.stack([lookup[tuple(row)] for row in rows])
        self.info=dict(version='nex-ambient/1',side=side,grid=[4,4],frames=view.n,
                       samples=len(unique),coefficients=hashlib.sha256(series.astype('<f8').tobytes()).hexdigest())
        self.bounce=None
        self.coeff=series.astype('f')
        self.side=side
        with Image.open(view.night/'assets/actor/subject.png',formats=['PNG']) as im:
            self.guard=fringe(np.asarray(im),view.plate.alpha,view.model.head.rig)
        self.info['fringe_pixels']=0 if self.guard is None else len(self.guard[0])

    def illuminate(self,view,k,actor,alpha,weather,base):
        # Use the same neutral map and rigid rotation as the eyes. A screen
        # gradient would stay put while the cheek turns through the light.
        uv,normal,_=view.model.project(view.turns[k],view.motion[k])
        coords=(uv-1)*.5
        head=view.model.head
        coeff=self.coeff[k]
        energy=coeff[:,0].mean()/.09375
        # Adapt gently to the measured room brightness. Keep a neutral key
        # even for a black wall and cap changes to a single exposure stop.
        light=np.maximum(0,evaluate(coeff,normal))
        shade=.56+.82*light/(.042+energy)
        face=head.face[...,None]
        hair=np.maximum(0,normal[...,0:1]*self.side)**2
        gain=np.clip(shade+.18*hair*(1-face),.50,1.62)
        # Fade towards the collar without painting a hard silhouette.
        weight=.44+.56*face
        factor=1+weight*(gain-1)
        gain=full(cv2.remap(factor,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE))
        # Remove the baked-in background and rain in linear space. Apply
        # only a delta, avoiding any unstable division at the fringe.
        surface=np.maximum(0,actor-view.plate.background*(1-alpha[...,None])-weather)
        # Preserve near-white catchlights. Do not move or add a pupil.
        keep=np.clip((1-surface.max(2,keepdims=True))/.38,0,1)
        change=surface*(gain-1)*keep*np.minimum(alpha[...,None]*4,1)
        lookup=full(uv)
        if self.guard is not None:
            trimmed=surface.copy()
            suppress(trimmed,alpha,self.guard,lookup)
            change+=(trimmed-surface)*gain
        options={}
        if self.bounce is not None:
            options=dict(tracking=self.bounce.rays[k],lit=np.maximum(0,surface+change),
                         pupil=view.signals[k,3])
        reflection=corneas(surface,lookup,view.eyes,view.doc['iris']['centres'],
                           view.records[k]['controls'],self.side,base,**options)
        adjusted=np.clip(actor+change+reflection,0,1)
        transmitted=view.plate.background*(1-alpha[...,None])+weather
        soften_highlights(adjusted,lookup,view.eyes,self.side,energy,alpha,transmitted)
        return adjusted,rgb8(adjusted**(1/2.2))
