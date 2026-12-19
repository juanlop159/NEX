"""Fit generated portraits only. OpenCV proposes rectangles. NEX resolves the features."""
import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'soundstage'))
from direction import NEURAL
from render import vector, digest
from attention import validate
from weather import binding
from worker import require


class Reject(ValueError):
    """Only a composition failure is eligible for another generation."""


def boxes(file):
    import cv2
    cv2.setNumThreads(1)
    with Image.open(file) as im:
        require(im.mode=='RGB' and im.size==(512,512) and im.format=='PNG','portrait PNG')
        pixels=np.asarray(im.convert('L'))
    models={}
    def detect(model,low,high):
        name='haarcascade_'+model+'.xml'
        path=Path(cv2.data.haarcascades)/name
        models[name]=digest(path)
        clf=cv2.CascadeClassifier(str(path))
        require(not clf.empty(),'missing Haar detector')
        items,counts=clf.detectMultiScale2(pixels,scaleFactor=1.06,minNeighbors=4,
                                           minSize=(low,low),maxSize=(high,high))
        return sorted([[float(x+w*.5),float(y+h*.5),int(w),int(n)]
                       for (x,y,w,h),n in zip(items,counts)], key=lambda b:(-b[3],b[0],b[1]))
    proposals=detect('frontalface_default',140,510)+detect('frontalface_alt2',140,510)
    strong=[b for b in proposals if b[3]>=12]
    if not strong:
        raise Reject('no frontal face')
    face=max(strong,key=lambda b:b[3])
    if any(np.hypot(a-face[0],b-face[1])>.44*max(w,face[2]) for a,b,w,n in strong):
        raise Reject('multiple faces')
    eyes=detect('eye',24,130)+detect('eye_tree_eyeglasses',24,130)
    if len(eyes)>40:
        raise Reject('ambiguous eyes')
    return dict(face=face,eyes=eyes,observer=cv2.__version__,models=models)


def solve(nex,file,proposals):
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        (root/'subject.png').write_bytes(file.read_bytes())
        (root/'boxes.json').write_text(json.dumps(proposals,allow_nan=False))
        lines=subprocess.check_output([str(nex.resolve()),'run',str(HERE/'fit.nex')],cwd=root,
            env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=30).splitlines()
    code=int(lines[0])
    if code:
        raise Reject({1:'no eye pair',2:'eye distance',3:'edge crop'}[code])
    require(len(lines)==5,'unexpected fit rows')
    return [vector(line,n).tolist() for n,line in zip((10,3,3,3),lines[1:])]


def garment(path,rig,text):
    # A colour hint in the lower part of the coat. Background can fool this test.
    wants={'yellow':(43,14),'blue':(219,31),'indigo':(232,32),'red':(0,20),'green':(124,40)}
    hit=next((k for k in wants if k in text.lower().replace(',',' ').split()),None)
    if hit is None:
        return None
    a,b=rig['eyes']
    d=b[0]-a[0]
    center=(a[0]+b[0])*.5
    start=min(455,int(rig['mouth'][1]+.88*d))
    with Image.open(path) as im:
        region=np.asarray(im.convert('HSV'),dtype='f')[start:,int(max(0,center-.85*d)):int(center+.85*d)]
    hue,s,v=np.moveaxis(region,-1,0)
    target,tol=wants[hit]
    distance=abs((hue*360/255-target+180)%360-180)
    mask=(distance<=tol)&(s>=80)&(v>=50)
    return dict(requested=hit,coverage=float(mask.mean()),matched=bool(mask.mean()>=.075))


def guide(raw,job):
    (x,y,u,v,left,right,nx,ny,confidence,roll),p,q,(mx,my,_)=raw
    d=u-x
    eyes=[[X,Y,r,.335*r,float(np.arctan(roll))] for X,Y,r in [(x,y,left),(u,v,right)]]
    rig=dict(job=job,eyes=eyes,nose=[nx,ny],mouth=[mx,my,.444*d,float(np.arctan(roll))])
    validate(rig)
    opt=[]
    for (cx,cy,r,h,_),(sx,sy,value) in zip(eyes,(p,q)):
        if value < 1:
            raise Reject('weak iris evidence')
        opt.append([cx+.94*(sx-cx),cy+.49*(sy-cy),min(.54*r,.104*d)])
    style=dict(seed=job['seed'],pigment=[.89,.73,.51,.39],eyes=opt,locks=[])
    binding(rig,style,[0,0])
    return rig,style


def fit(nex,file,job,text,proposals=None):
    if proposals is None:
        proposals=boxes(file)
    raw=solve(nex,file,proposals)
    try:
        rig,style=guide(raw,job)
    except ValueError as exc:
        raise Reject(str(exc)) from exc
    return dict(boxes=proposals,measured=raw,rig=rig,style=style,
                wardrobe=garment(file,rig,text),subject=digest(file))


def silhouette(rig):
    # The head width scales with interocular distance. Do not lock an entire
    # rectangular backdrop. Keep a continuous neck and lower jacket.
    a,b=rig['eyes']
    d=b[0]-a[0]
    x,y=(a[0]+b[0])/2,(a[1]+b[1])/2
    m=rig['mouth'][1]
    sides=[]
    for s in (-1,1):
        points=[(.64,y-1.78*d),(1.12,y-1.42*d),(1.32,y-.78*d),(1.33,y+.18*d),
                (1.23,y+.72*d),(.96,m+.19*d),(.80,m+.64*d),(1.34,m+.93*d),
                (2.30,m+1.24*d),(2.60,512)]
        edge=[]
        for w,v in points:
            point=[round(float(np.clip(x+s*w*d,0,512)),2),round(float(np.clip(v,0,512)),2)]
            if edge and point[1]==edge[-1][1]:
                if v<=0:
                    edge[-1]=point
                continue
            edge.append(point)
        sides.append(edge)
    return sides[0]+sides[1][::-1]
