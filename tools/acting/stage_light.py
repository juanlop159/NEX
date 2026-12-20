"""Optional velvet wings and travelling stage light for a neutral studio plate."""
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image

from render import digest, vector
from worker import require

PROGRAM=Path(__file__).with_suffix('.nex')


def score(exe,signals,mode='run'):
    with tempfile.TemporaryDirectory() as td:
        (Path(td)/'stage.json').write_text(json.dumps(signals.tolist(),allow_nan=False))
        raw=subprocess.check_output([exe,mode,PROGRAM],cwd=td,timeout=45)
    rows=np.stack([vector(s,4) for s in raw.splitlines()])
    folds,ticks=rows[:896],rows[896:]
    require(ticks.shape==(len(signals),4) and np.array_equal(ticks[:,0],np.arange(len(signals)))
            and np.allclose(ticks[:,3],signals[:,2],rtol=0,atol=1e-12)
            and np.allclose(np.sum(folds[:,1:3]**2,axis=1),1,rtol=0,atol=1e-10)
            and np.all((folds[:,3]>0)&(folds[:,3]<=1)),'invalid stage geometry')
    return folds.astype('f'),ticks


def ramp(a):
    t=np.clip(a,0,1)
    return t*t*(3-2*t)


def coverage(rgb):
    """Require a light neutral surround. Leave dark enclosed voids in the instrument."""
    require(rgb.shape==(512,512,3) and rgb.dtype==np.uint8,'invalid instrument plate')
    # Work on the source, before the camera rolls off the highlights.
    low=rgb.min(2).astype('f')
    chroma=rgb.max(2)-low
    white=(low>95)&(chroma<32)
    require(white[:42].mean()>.84 and white[:340,:12].mean()>.75 and white[:340,-12:].mean()>.75
            and .18<(~white[:416]).mean()<.68,'need a dark instrument on a neutral studio background')
    curtain=ramp((low-72)/68)*ramp((52-chroma)/34)
    # Use the floor's neutral grey as a diffuse receiver. Its shadows
    # belong to the instrument and must survive the change of lighting.
    floor=ramp((low-34)/63)*ramp((48-chroma)/28)
    return curtain,floor,low/255


def blur(image,radius):
    return cv2.GaussianBlur(image,(0,0),radius)


class Stage:
    def __init__(self,rgb,camera,folds,ticks):
        self.ticks=ticks
        span,left,top=(camera[k] for k in ('span','left','top'))
        curtain,floor,grey=coverage(rgb)
        y,x=np.indices((504,896),dtype='f')
        u=(x+.5-left)/span
        v=(y+.5+top)/span
        def project(plane):
            strip=cv2.resize(plane,(span,span),interpolation=cv2.INTER_LINEAR)[top:top+504]
            return cv2.copyMakeBorder(strip,0,0,left,896-span-left,cv2.BORDER_REPLICATE)

        # Shift the weave very slightly along its vertical axis. The cloth
        # is stationary, only the incident half space and irradiance vary.
        z,nx,nz,depth=folds.T
        seam=ramp((v-.718)/.070)
        lift=.70+.30*np.cos(5.7*(u-.48))
        self.u=u
        floor_mask=seam*project(floor)
        wall_mask=(1-seam)*project(curtain)
        instrument=1-floor_mask-wall_mask
        # A hanging fold opens as the cloth drops. Offset the tangent
        # coordinate using gravity and stagger the gathering points.
        sag=v*v*(6*np.sin(x*.030)+11*np.sin(x*.018+.71))
        bent=np.clip(x+sag+z*.08,0,895)
        def drape(value):
            return np.interp(bent,np.arange(896),value).astype('f')
        depth=drape(depth)
        self.nx=nx=drape(nx)
        self.nz=nz=drape(nz)
        # One overhead rake on the fabric, dim at the wings and hem.
        rake=np.exp(-8*(u-.74+.48*v)**2-2.5*(v-.19)**2)
        silk=depth*wall_mask*lift*(.09+1.26*rake)
        backdrop=np.zeros((504,896,3),'f')
        # Cross-light from the wings, a pool on the floor, and a dark
        # return at the foot of the curtain. All operations are linear.
        def add(value,tint):
            backdrop[:]+=value[...,None]*np.array(tint,'f')
        amber=np.maximum(0,.87*nx+.49*nz)**1.5
        cool=np.maximum(0,.56*nz-.83*nx)
        add(wall_mask,(.005,.002,.005))
        add(silk*amber*blur(project(grey),10)*(.6+.4*np.cos(4*v)),(.28,.061,.016))
        add(silk*cool*(.35+v),(.046,.044,.107))
        floor_light=floor_mask*project(grey)**2.2
        pool=np.exp(-5*(u-.51)**2-42*(v-.878)**2)
        add(floor_light*(.4+.6*pool),(.064,.019,.008))
        add(floor_light*pool*(.1+depth*amber),(.12,.057,.024))
        add(floor_light*(1-pool),(.012,.034,.081))
        # Preserve wood colour and lacquer highlights from the actual plate.
        wood=project((rgb.astype('f')/255)**2.2)*instrument[...,None]
        backdrop+=wood*np.array([.32,.32,.28],'f')
        add(instrument,(.0016,.0018,.0035))
        rim=np.maximum(0,cv2.Sobel(instrument,cv2.CV_32F,0,1,ksize=3)/4)
        add(rim,(.061,.040,.031))
        self.still=blur(backdrop,2.05)
        self.body=blur(wood*np.array([.87,.86,.49],'f')+
                       (rim+.032*instrument)[...,None]*np.array([.18,.088,.025],'f'),2.35)
        self.bounce=blur((floor_light*pool)[...,None]*np.array([.51,.24,.087],'f'),3.8)
        self.skirt=(silk*(1.10-v))[...,None]*np.array([.16,.048,.011],'f')

    def paint(self,k):
        _,dx,dz,flux=self.ticks[k]
        if flux==0:
            return self.still
        # Cone footprint on the instrument, larger and softer at the back.
        beam=np.exp(-4.7*(self.u-.5-.41*float(dx))**2)[...,None]
        cos=np.maximum(0,self.nx*float(dx)+self.nz*float(dz))
        return self.still+float(flux)*(beam*(self.body+self.bounce)+
                               (.38+.62*beam)*blur(self.skirt*cos[...,None],3.4))


def prepare(exe,view):
    path=view.night/'assets/scene/scene.png'
    stamp=digest(path)
    require(stamp==next((x['image'] for x in view.doc['stages'] if x['stage']=='scene'),None),
            'changed studio plate')
    with Image.open(path,formats=['PNG']) as image:
        rgb=np.array(image)
    folds,ticks=score(exe,view.signals)
    stage=Stage(rgb,view.camera,folds,ticks)
    return stage,dict(version='nex-stage/1',plate=stamp,key=ticks.tolist())
