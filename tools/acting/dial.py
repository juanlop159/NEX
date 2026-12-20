"""Bind an editable NEX dial to the original plate, before hair and weather."""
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

PROGRAM=Path(__file__).with_name('dial.nex')
SIZE=384


def instant(value,place):
    if value=='auto':
        hits=set(re.findall(r'\b(midnight|noon|medianoche|mediodía)\b',place.lower()))
        require(len(hits)==1,'specify the time as HH:MM:SS')
        return 0 if hits.pop() in ('midnight','medianoche') else 43200
    require(re.fullmatch(r'(?:[0-9]{4}(?:[0-9]{2})?|[0-9]{2}:[0-9]{2}(?::[0-9]{2})?)',value),
            'use HH:MM or HH:MM:SS on a 24-hour clock')
    digits=value.replace(':','')
    h,m,s=int(digits[:2]),int(digits[2:4]),int(digits[4:] or '0')
    require(h<24 and m<60 and s<60,'invalid clock time')
    return (60*h+m)*60+s


def schedule(exe,start,frames,warm,size=SIZE,mode='run'):
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        (root/'dial.json').write_text(json.dumps([start,frames,size,int(warm)]))
        rows=subprocess.check_output([exe,mode,PROGRAM],cwd=td,timeout=90).splitlines()
        require(len(rows)==frames,'missing clock samples')
        motion=np.stack([vector(row,8) for row in rows])
        ticks=np.arange(frames)
        require((motion[:,0]==ticks).all() and (motion[:,1]==(20*start+ticks)%1728000).all()
                and np.allclose(np.linalg.norm(motion[:,2:].reshape(-1,2),axis=1),1,rtol=0,atol=1e-9),
                'invalid clock trajectory')
        face=None
        if size:
            with Image.open(root/'face.png',formats=['PNG']) as im:
                require(im.size==(size,size) and im.mode=='RGB','invalid clock face')
                face=np.array(im)
    return motion,face


def locate(gray):
    # The neural plate may include other circular objects. Only accept
    # a sustained outer edge surrounding high-contrast radial markings.
    require(gray.shape==(512,512) and gray.dtype==np.uint8,'invalid scene')
    found=cv2.HoughCircles(cv2.GaussianBlur(gray,(5,5),1.25),cv2.HOUGH_GRADIENT,
                           1,36,param1=95,param2=32,minRadius=36,maxRadius=158)
    choices=[]
    theta=(np.arange(360)-15)*np.pi/180
    for x,y,r in ([] if found is None else found[0,:80].astype(float)):
        if min(x,y,511-x,511-y)<r*.97:
            continue
        radius=np.arange(15,124)[:,None]*r*.01
        polar=cv2.remap(gray,(x+radius*np.cos(theta)).astype('f'),
                        (y+radius*np.sin(theta)).astype('f'),cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE).astype('f')
        band=polar[35:67]
        middle=float(np.median(band))
        sign=1 if middle<128 else -1
        paper=(band-middle)*sign
        ink=paper.reshape(len(band),12,-1)
        sectors=int((np.mean(ink>64,axis=(0,2))>.026).sum())
        light=float((paper>64).mean())
        step=(polar[96:105].mean(0)-polar[70:77].mean(0))*sign
        edge=float((step>36).mean())
        if sectors<10 or not .04<light<.46 or edge<.72:
            continue
        # Use the steepest consistent wall transition, not an inner
        # engraving. Radii and centres are in original plate pixels.
        jumps=(polar[77:101]-polar[73:97])*sign
        rise=jumps.max(0)
        if (rise>32).mean()<.72:
            continue
        rim=float(np.median(jumps.argmax(0)[rise>32]+90))
        rad=r*rim*.01
        if not 36<=rad<=160:
            continue
        choices.append((edge+sectors/12,[round(x+.5),round(y+.5),round(rad)]))
    require(choices,'no supported clock dial; provide --esfera X,Y,R')
    require(len(choices)==1,'ambiguous clock dials; provide --esfera X,Y,R')
    return choices[0][1]


def projection(camera,plate):
    require(len(plate)==3 and all(type(a) is int for a in plate),'use --esfera X,Y,R')
    x,y,r=plate
    require(36<=r<=160 and r<=min(x,y,512-x,512-y),'clock outside source')
    scale=camera['span']/512
    a,b,s=camera['left']+x*scale,y*scale-camera['top'],r*scale
    require(min(a,b,896-a,504-b)>=s,'clock outside camera; adjust --foco')
    return [a,b,s]


def dial(exe,view,time,plate):
    place=json.loads((view.night/'result.json').read_bytes())['place'].lower()
    start=instant(time,place)
    if plate is None:
        require(re.search(r'\b(clock|clockface|reloj)\b',place),'location does not mention a clock; provide --esfera X,Y,R')
        with Image.open(view.night/'assets/scene/scene.png',formats=['PNG']) as im:
            plate=locate(np.asarray(im.convert('L')))
        kind='detected'
    else:
        kind='explicit'
    screen=projection(view.camera,plate)
    amber=bool(re.search(r'\b(amber|warm|ámbar|ambar|brass|latón|laton)\b',place))
    poses,face=schedule(exe,start,view.n,amber)
    info=dict(version='nex-dial/1',start=start,plate=plate,screen=screen,amber=amber,anchor=kind,
              trajectory=hashlib.sha256(poses.astype('<f8').tobytes()).hexdigest(),
              face=hashlib.sha256(face.tobytes()).hexdigest())
    return Clock(face,poses,screen,amber),info


class Clock:
    def __init__(self,face,poses,screen,amber):
        self.poses=poses
        self.face=face
        x,y,s=screen
        self.s=s
        self.amber=amber
        self.box=(slice(max(0,int(y-1.8*s)),min(504,int(y+1.8*s)+1)),
                  slice(max(0,int(x-1.8*s)),min(896,int(x+1.8*s)+1)))
        gy,gx=np.mgrid[self.box]
        u=(gx.astype('f')+.5-x)/s
        v=(gy.astype('f')+.5-y)/s
        self.radius=np.hypot(u,v)
        self.position=(u,v)
        self.uv=np.stack((u,v),axis=2)*(SIZE/2)+(SIZE-1)/2
        # A cast shadow from the bezel, with a confined amber bounce
        # into the original wall detail. Work in linear RGB.
        cut=np.clip((1.76-self.radius)*6,0,1)
        self.body=np.clip((1.035-self.radius)*s/2+.5,0,1)[...,None]
        shadow=np.maximum(0,np.hypot(u-.048,v-.084)-1)
        self.shade=(1-.72*np.exp(-shadow*shadow*82)*cut)[...,None]
        self.spill=(np.exp(-np.maximum(0,self.radius-1)*3.7)*cut*(1-.10*v))[...,None]
        self.tint=np.array([.245,.096,.019] if amber else [.065,.058,.037],dtype='f')

    def hands(self,k):
        # Render against the same supersampled enamel. Directed unit
        # vectors are absolute-time NEX results, never integrated deltas.
        frame=self.face.copy()
        radius=SIZE/2
        angles=self.poses[k,2:].reshape(3,2)
        def point(v):
            return tuple(np.rint(((v+1)*radius-.5)*16).astype(int))
        def bar(j,end,tail,width,color,offset=0.):
            p=angles[j]
            cv2.line(frame,point(offset-tail*p),point(offset+end*p),color,width,cv2.LINE_AA,4)
        for j,end in enumerate((.44,.708,.755)):
            bar(j,end,.088,[15,10,5][j],(122,98,74),.018)
        for j,end in enumerate((.44,.708)):
            p=angles[j]
            normal=np.array([-p[1],p[0]])*(.044 if j==0 else .03)
            points=np.array([point(t*p+q*normal) for t,q in
                            ((-.106,-.58),(.12,-1),(end-.065,-.52),(end,0),
                             (end-.065,.52),(.12,1),(-.106,.58))],np.int32)
            cv2.fillConvexPoly(frame,points,(18,23,27),cv2.LINE_AA,4)
        cv2.circle(frame,point(angles[0]*0),13*16,(56,44,29),-1,cv2.LINE_AA,4)
        bar(2,.755,.14,5,(202,30,27))
        cv2.circle(frame,point(angles[2]*.677),7*16,(215,36,23),-1,cv2.LINE_AA,4)
        cv2.circle(frame,point(angles[0]*0),7*16,(197,135,64),-1,cv2.LINE_AA,4)
        return frame

    def paint(self,base,k):
        result=base.copy()
        patch=result[self.box]
        wall=patch*self.shade
        wall+=self.spill*self.tint*(.29+wall*1.82)
        image=cv2.remap((self.hands(k).astype('f')/255)**2.2,self.uv,None,cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        u,v=self.position
        # Glancing light on the glass, not baked into the moving hands.
        reflection=np.exp(-90*(v+.23*u+.56)**2)*(self.radius<.834)
        image=image*.84+reflection[...,None]*np.array([.025,.026,.027],dtype='f')
        # Blur the premultiplied difference only. Neither the actor nor
        # the plate beyond the lamp receives this lens blur a second time.
        change=(image-wall)*self.body
        wall+=cv2.GaussianBlur(change,(0,0),max(.56,self.s*.0075))
        patch[:]=np.clip(wall,0,1)
        return result
