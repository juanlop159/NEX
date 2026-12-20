"""Optional fixed platform signal and a travelling reflection in plate space."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image

from render import vector
from worker import require

PROGRAM=Path(__file__).with_name('platform_light.nex')
RED=np.array([1,.039,.012],dtype='f')
WARM=np.array([1,.462,.222],dtype='f')


def light(exe,signals,n=20,mode='run'):
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)
        (path/'platform.json').write_text(json.dumps([n,signals.tolist()],allow_nan=False))
        raw=subprocess.check_output([exe,mode,PROGRAM],cwd=td,timeout=60)
        ticks=np.stack([vector(line,3) for line in raw.splitlines()])
        require(ticks.shape==(len(signals),3) and np.array_equal(ticks[:,0],np.arange(len(signals)))
                and np.all(np.abs(ticks[:,1])<1) and np.allclose(ticks[:,2],signals[:,2],rtol=0,atol=1e-12),
                'invalid platform lighting')
        with Image.open(path/'post.png',formats=['PNG']) as im:
            require(im.size==(6*n,18*n) and im.mode=='RGB','invalid platform post')
            return ticks,np.array(im)


def vanishing(rgb):
    """Only trust a pair of continuous, converging luminous ceiling strips."""
    require(rgb.shape==(512,512,3) and rgb.dtype==np.uint8,'invalid scene')
    white=(rgb[:200].min(2)>216).astype('i')
    lines=[]
    for half in np.split(white,2,axis=1):
        y=np.flatnonzero((half.sum(1)>=5)&(half.sum(1)<=45))
        require(len(y)>=168,'need two ceiling strips or --poste and --horizonte')
        x=(half[y]@np.arange(256))/half[y].sum(1)+256*len(lines)
        m,c=np.polyfit(y,x,1)
        require(np.quantile(abs(x-m*y-c),.93)<4 and .4<m*(1-2*len(lines))<1.24,
                'ambiguous perspective, use --poste and --horizonte')
        lines.append((m,c))
    (a,b),(c,d)=lines
    y=(d-b)/(a-c)
    x=a*y+b
    require(186<x<326 and 215<y<280,'unsupported vanishing point')
    return float(x),float(y)


def anchors(rgb,camera,place,post,horizon):
    # Coordinates are in final screen pixels. Exclude the entire actor
    # rectangle, including any extended hair or collar, on every frame.
    side=1 if camera['x']>=384 else -1
    origin=0 if side==1 else 512
    if post is None and horizon is None:
        place=place.lower()
        require(re.search(r'\b(platform|station|andén|anden|estación)\b',place)
                and re.search(r'\b(red signal|señal roja|senal roja)\b',place)
                and re.search(r'\b(wet|puddle|mojad[oa]|charco)\b',place),
                'ambiguous place, specify --poste and --horizonte')
        vx,vy=vanishing(rgb)
        scale=camera['span']/512
        hx=round(camera['left']+vx*scale)
        hy=round(vy*scale-camera['top'])
        # Set the projector on the near shoulder. Moving its foot closer
        # to the horizon shrinks it in proportion to inverse depth.
        r=round(10*scale)
        x,y=hx-side*14*r,hy+7*r
        source='ceiling'
    else:
        require(post and horizon and len(post)==3 and len(horizon)==2,
                'use --poste X,Y,R and --horizonte X,Y together')
        x,y,r=post
        hx,hy=horizon
        source='manual'
    require(7<=r<=14 and 155<=hy<=294 and 5*r<=y-hy<=10*r and y<=365
            and y-17*r>=5 and 8*r<=side*(hx-x)<=24*r,'unsafe platform perspective')
    require(origin+6*r<=x<=origin+384-6*r and origin+96<=hx<=origin+288
            and camera['left']+5*r<=x<=camera['left']+camera['span']-5*r,
            'platform outside free side of camera')
    return dict(version='nex-platform/1',anchor=source,base=[x,y],horizon=[hx,hy],radius=r,
                red=[x+.10*side*r,y-10.15*r],side=side)


def blur(data,sigma):
    return cv2.GaussianBlur(data,(0,0),sigma)


class Platform:
    def __init__(self,info,post):
        self.info=info
        side=info['side']
        self.region=slice(0,384) if side==1 else slice(512,896)
        self.x=info['base'][0]-self.region.start
        r=self.r=info['radius']
        self.yy,self.xx=np.indices((504,384),dtype='f')
        self.xx+=self.region.start
        # Render the visor, lens and silhouette in premultiplied linear light.
        coat=(post/np.float32(255))**2.2
        lit=(post[:,:,0]>165)&(post[:,:,1]<160)
        coat[:,:,0]+=lit*.59
        body=np.dstack((coat,np.any(post,2).astype('f')))
        if side<0:
            body=body[:,::-1]
        body=cv2.resize(body,(6*r,18*r),interpolation=cv2.INTER_AREA)
        body=blur(body,.13*r)
        self.body=body
        self.fixed=None

    def settle(self,background):
        x,y=self.info['base']
        r=self.r
        u=(self.xx-x)/r
        v=(self.yy-y)/r
        # Roughness is static in world space. Couple glints to the local
        # generated gravel and band-limit them before the shutter samples.
        h=self.info['horizon'][1]
        depth=np.clip((self.yy-h)/(y-h),.08,5)
        light=background.mean(2)
        relief=(light-blur(light,3))/(.004+light)
        # Near the horizon a pixel covers more ground. Increase the
        # projected width of ripple crests towards the camera. Two
        # octaves of independent static slopes avoid repeated rings.
        rng=np.random.default_rng(712)
        def roughness(cols,rows):
            field=rng.standard_normal((rows,cols)).astype('f')
            return cv2.remap(field,(self.xx-self.region.start)*cols/(384*depth**.34),
                             self.yy*rows/504,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
        ripple=roughness(68,361)
        sparkle=roughness(181,504)
        facets=np.clip(.43+.61*ripple+.43*sparkle+1.85*relief,.015,2.4)
        edge=np.clip((191.5-np.abs(self.xx-self.region.start-191.5))/24,0,1)
        self.wet=blur(facets**2,.84)*edge
        self.wet*=np.clip((self.yy-h-6)/32,0,1)
        self.wave=depth**.57*(.48*roughness(54,202)+.32*sparkle)
        self.width=.98+.36*depth
        self.surface=np.exp(-.034*(v-6)**2)*self.wet
        # The virtual image of a vertical lamp is below its mounting
        # point by the same projected height on a level wet surface.
        floor=self.wet*np.clip((v-.10)/1.1,0,1)
        pool=np.exp(-.5*((u+self.wave*.51)/(.58+.13*depth))**2)
        reflection=pool*floor*(.110*np.exp(-.016*(v-10.15)**2)+.014)
        contact=.74*np.exp(-.5*((u/1.85)**2+(v/.36)**2))
        shadow=.38*np.exp(-.62*u*u-.08*v*v)*np.clip(v,0,1)
        base=background*(1-np.maximum(contact,shadow))[...,None]
        base+=reflection[...,None]*RED
        area=base[y-17*r:y+r,self.x-3*r:self.x+3*r]
        area[:]=area*(1-self.body[:,:,3:])+self.body[:,:,:3]
        dx,dy=self.info['red']
        d2=((self.xx-dx)/r)**2+((self.yy-dy)/r)**2
        aura=.10*np.exp(-.33*d2)+.014*np.exp(-.060*d2)
        base+=aura[...,None]*RED
        self.fixed=base

    def paint(self,base,k):
        # Lens holds one static background for the entire camera.
        if self.fixed is None:
            self.settle(base[:,self.region])
        cx,energy=self.info['key'][k]
        out=base.copy()
        t=(self.xx-cx)/self.r
        trace=(t+self.wave*.43)/self.width
        spec=.171*np.exp(-1.52*trace**2)+.021*np.exp(-.137*trace**2)
        out[:,self.region]=self.fixed+(self.surface*spec*energy)[...,None]*WARM
        return out


def prepare(exe,view,post,horizon):
    place=json.loads((view.night/'result.json').read_bytes())['place']
    with Image.open(view.night/'assets/scene/scene.png',formats=['PNG']) as im:
        info=anchors(np.array(im),view.camera,place,post,horizon)
    path,body=light(exe,view.signals)
    info['projector']=hashlib.sha256(body.tobytes()).hexdigest()
    info['key']=[[float(info['horizon'][0]+79*x),float(energy)] for _,x,energy in path]
    return Platform(info,body),info
