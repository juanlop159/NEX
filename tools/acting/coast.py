"""Optional lantern and deep-water reflections on a projected coastal set."""
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from render import vector
from worker import require

PROGRAM=Path(__file__).with_suffix('.nex')


def spectrum(exe,flux,mode='run'):
    with tempfile.TemporaryDirectory() as td:
        (Path(td)/'coast.json').write_text(json.dumps(flux,allow_nan=False))
        lines=subprocess.check_output([exe,mode,PROGRAM],cwd=td,timeout=30).splitlines()
    waves=np.stack([vector(s,5) for s in lines[:8]])
    ticks=np.stack([vector(s,3) for s in lines[8:]])
    require(len(ticks)==len(flux) and np.array_equal(ticks[:,0],np.arange(len(ticks)))
            and np.allclose(ticks[:,1]*20,ticks[:,0],rtol=0,atol=1e-10)
            and np.all((ticks[:,2]>0)&(ticks[:,2]<=1)),'invalid wave clock')
    return waves,ticks


def ease(a):
    s=np.clip(a,0,1)
    return s*s*(3-2*s)


class Beacon:
    def __init__(self,base,camera,coordinates,sky,waves,ticks):
        require(len(coordinates)==5,'expected lamp X,Y, horizon, foot and end of water in plate pixels')
        u,v,h,foot,end=coordinates
        require(18<=u<=494 and 18<=v<h-12 and h+8<=foot<=h+110 and foot+60<=end<=496,
                'invalid lighthouse geometry')
        self.base=base
        self.ticks=ticks
        scale=camera['span']/512
        cx=camera['left']+u*scale
        cy=v*scale-camera['top']
        # The lantern must stay clear of the actor and visible in the crop.
        require(16<=cx<=880 and 16<=cy<=488 and
                (cx>camera['x']+528 or cx<camera['x']-16),'lamp outside open side of frame')
        self.rgb=np.array([1.,.54,.20],'f')
        y,x=np.indices(base.shape[:2],dtype='f')+.5
        r2=((x-cx)**2+(y-cy)**2)/scale**2
        self.lamp=(1.25*np.exp(-r2/15)+.22*np.exp(-r2/85)+.03*np.exp(-r2/440))[...,None]*self.rgb
        self.patch=np.s_[max(0,int(foot*scale)-camera['top']):max(0,int(np.ceil(end*scale))-camera['top']),
                         camera['left']:camera['left']+camera['span']]
        px=(x[self.patch]-camera['left'])/scale
        py=(y[self.patch]+camera['top'])/scale
        require(px.size and py.max()-py.min()>=48,'water outside crop')
        # Project the declared horizontal band onto a horizontal plane.
        # Assumed eye height 4 m and focal length 512 source pixels.
        z=2048/(py-h)
        world=(px-256)*z/512
        distance=2048/(foot-h)
        lamp_x=(u-256)*distance/512
        lamp_y=4+(h-v)*distance/512
        dx=lamp_x-world
        dz=distance-z
        l=np.sqrt(dx*dx+lamp_y**2+dz*dz)
        d=np.sqrt(world*world+16+z*z)
        # Solve the half-vector slopes for the local normal that would
        # reflect the elevated lantern back into the lens at each point.
        hy=lamp_y/l+4/d
        self.half=((dx/l-world/d)/hy,(dz/l-z/d)/hy)
        self.falloff=np.minimum(1,(distance/l)**2)
        self.modes=[]
        for kx,kz,omega,slope,phase in waves:
            k=np.hypot(kx,kz)
            # Dampen subpixel waves towards the horizon. Precompute the
            # spatial basis so time values can be visited out of order.
            footprint=k*z*z/(2048*scale)
            weight=slope*np.exp(-.12*footprint**2)
            angle=kx*world+kz*z+phase
            self.modes.append((np.float32(kx/k),np.float32(kz/k),omega,
                               (weight*np.cos(angle)).astype('f'),(weight*np.sin(angle)).astype('f')))
        # A conservative wet mask excludes silhouettes and dark rocks.
        grey=cv2.remap(sky,px-.5,py-.5,cv2.INTER_LINEAR)
        wet=ease((grey-62)/69)*ease((py-foot)/14)*ease((end-py)/15)
        require(float(wet.mean())>.16,'insufficient visible water')
        # Resolve the matte at the same focus as the background. A sharp
        # source-space rock would otherwise punch holes in a soft reflection.
        self.wet=cv2.GaussianBlur(wet,(0,0),2.35*scale)[...,None]
        self.info=dict(center=[cx,cy],geometry=coordinates,modes=len(waves),pixels=int((wet>.5).sum()))

    def paint(self,k):
        _,t,power=self.ticks[k]
        nx=np.zeros(self.wet.shape[:2],'f')
        nz=np.zeros_like(nx)
        for x,z,omega,c,s in self.modes:
            wave=c*float(np.cos(omega*t))+s*float(np.sin(omega*t))
            nx+=x*wave
            nz+=z*wave
        hx,hz=self.half
        lobe=np.exp(-.5*(((hx-nx)/.046)**2+((hz-nz)/.049)**2))
        spec=lobe*self.falloff*float(power)
        # Add radiance in linear space and defocus it behind the actor.
        # No source pixel is moved and rocks do not move with the water.
        base=self.base[self.patch]
        sky=base*np.clip(3.95*nz[...,None],-.56,.72)
        light=sky+.52*spec[...,None]*self.rgb
        delta=cv2.GaussianBlur(light*self.wet,(0,0),1.38,borderType=cv2.BORDER_CONSTANT)
        out=self.base+float(power)*self.lamp
        out[self.patch]+=delta*self.wet
        return np.maximum(out,0)
