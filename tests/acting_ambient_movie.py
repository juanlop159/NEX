"""Compare registered structure, directional lighting, RGB, encoded stream and sound."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from acting_movie import ROOT,sha as digest
from acting_platform_movie import decode,frame,metadata,sha,verify
from acting_wide_identity import projected
from panorama import View,full
from wide_export import audio_hash,packets


def gradient(im):
    f=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('f')
    return np.stack([cv2.Sobel(f,-1,i,1-i) for i in (0,1)],axis=2)


def measure(old,new):
    a,b=gradient(old),gradient(new)
    centre=a[2:-2,2:-2]
    scores=cv2.matchTemplate(b,centre,cv2.TM_CCORR_NORMED)
    peak=int(np.max(np.abs(np.unravel_index(scores.argmax(),scores.shape)-np.array([2,2]))))
    ratio=float(np.linalg.norm(b[2:-2,2:-2])/np.linalg.norm(centre))
    return peak,float(scores[2,2]),ratio


def regions(uv,eyes,rig,shift):
    lookup=full(uv)
    for zone in projected(lookup,eyes,rig['mouth']):
        x,y,w,h=cv2.boundingRect(zone.astype('uint8'))
        x+=shift
        assert w>5 and h>5 and x>=5 and y>=5 and x+w<=891 and y+h<=499
        yield np.s_[y-5:y+h+5,x-5:x+w+5]
    a,b=eyes
    d=b[0]-a[0]
    u,v=lookup[::2,::2].transpose(2,0,1)
    u=(u-(a[0]+b[0])/2)/d
    v=(v-(a[1]+b[1])/2)/d
    # Symmetric cheek samples in the rest pose. Reject global RGB
    # transforms using a fit on both cheeks, not the unmodified backdrop.
    y,x=np.nonzero((abs(u)>.21)&(abs(u)<.75)&(v>.24)&(v<.65))
    assert len(y)>100 and (2*x+shift>=0).all() and (2*x+shift<896).all()
    yield (2*y,2*x+shift),u[y,x]


def relight(before,after,near):
    x=np.column_stack((before,np.ones(len(before))))
    model=np.linalg.lstsq(x,after,rcond=None)[0]
    residual=float(np.abs(x@model-after).mean())
    luma=np.array([.2126,.7152,.0722])
    change=(after@luma+5)/(before@luma+5)
    contrast=np.median(change[near])-np.median(change[~near])
    return residual,float(contrast)


class Comparison:
    def __init__(self,encoded,coat):
        self.encoded=encoded
        self.coat=coat
        self.scores=[]
        self.light=[]
        self.seam=[]
        self.counterexamples=[]

    def observe(self,before,after,boxes,side,k):
        # Neither actor nor the 64-pixel shoulder extension reaches this area.
        outside=np.s_[:,:280] if side<0 else np.s_[:,608:]
        if not self.encoded:
            assert np.array_equal(before[outside],after[outside]),('background',k)
        for j,box in enumerate(boxes[:3]):
            old,new=before[box],after[box]
            result=measure(old,new)
            self.scores.append(result)
            if k==0:
                assert measure(old,np.roll(old,1,axis=1))[0]==1,('shift undetected',j)
        indices,u=boxes[-1]
        original,lit=before[indices],after[indices]
        near=u*side>0
        self.light.append(relight(original,lit,near))
        if k%10==0:
            tinted=np.rint(original*np.array([.82,.94,.89])+[5,2,1]).astype('uint8')
            self.counterexamples.append(relight(original,tinted,near)[0])
        if self.coat:
            self.seam.append([float(im[350,862:867].mean(1).max()) for im in (before,after)])

    def summary(self):
        peak,score,ratio=np.asarray(self.scores).T
        res,direction=np.median(self.light,axis=0)
        info=dict(features=len(peak),peak_px=int(peak.max()),away=int((peak>0).sum()),
                  worst_correlation=score.min(),rms_range=[ratio.min(),ratio.max()],
                  affine_residual=res,near_minus_far=direction,negative_max=max(self.counterexamples))
        if self.seam:
            info['seam']=np.median(self.seam,axis=0).tolist()
        return info


def validate(row,encoded):
    assert row['peak_px']<=int(encoded),('displacement',row)
    assert row['worst_correlation']>(.75 if encoded else .90),('detail',row)
    lo,hi=row['rms_range']
    assert .55<lo<=hi<1.60,('texture',row)
    assert row['affine_residual']>1>row['negative_max'] and row['near_minus_far']>0,('lighting',row)
    if 'seam' in row:
        old,new=row['seam']
        assert old-new>=25,('coat',row)


def audit(exe,night,square,base,dest):
    (take,s),(a,h),(b,j)=map(metadata,(square,base,dest))
    recipe,update=a['request'],b['request']
    n=take['plan']['frames']
    assert n in (160,280) and recipe['film']==s and recipe['source']==take['source']
    assert recipe['frames']==n and recipe['fps']==20 and recipe['unet']==0
    assert a['camera']==b['camera']==recipe['camera']==update['camera']
    before,after=recipe['programs'],update['programs']
    assert 'ambient' not in recipe and update==dict(recipe,ambient=update['ambient'],programs=after)
    assert after==dict(before,tools=after['tools']) and after['renderer']==take['programs']
    assert set(after['tools'])==set(before['tools'])|{'ambient.nex','ambient.py'}
    for name,stamp in after['tools'].items():
        if name not in ('plano','panorama.py','ambient.nex','ambient.py'):
            assert stamp==before['tools'][name]
        assert stamp==digest((ROOT if name in ('plano','entrega') else ROOT/'tools/acting')/name)
    tag=update['ambient']
    shift=b['camera']['x']
    assert tag['version']=='nex-ambient/1' and tag['frames']==n and 1<=tag['samples']<=n
    assert tag['side']==(1 if shift<=0 else -1) and len(bytes.fromhex(tag['coefficients']))==32
    for doc in (a,b):
        assert doc['preview'] is False and doc['unet']==0 and len(doc['frames'])==n
        token=sha(json.dumps(doc['request'],sort_keys=True,separators=(',',':'),allow_nan=False).encode('ascii'))
        for k,row in enumerate(doc['frames']):
            assert row['tick']==k and row['camera']==token and row['input']==take['frames'][k]['sha256']
    control,oldtrack=verify(base,a,n)
    changed,track=verify(dest,b,n)
    assert oldtrack==track==packets(square/'film.mp4',n,(512,512))
    v=View(exe,night,square,[0,0,0])
    # This diagnostic window belongs only to the Eli rain fixture.
    coat=bool(recipe.get('platform')) and shift==384 and n==160
    png,video=Comparison(False,coat),Comparison(True,coat)
    left,right=hashlib.sha256(),hashlib.sha256()
    with decode(base) as p,decode(dest) as q:
        for k,(x,y) in enumerate(zip(control,changed,strict=True)):
            original,encoded,_=frame(x,a['frames'][k],left,p)
            lit,movie,_=frame(y,b['frames'][k],right,q)
            uv,_,_=v.model.project(v.turns[k],v.motion[k])
            assert sha(uv.tobytes())==v.maps[str(k)]
            zones=list(regions(uv,v.eyes,v.model.head.rig,shift))
            png.observe(original,lit,zones,tag['side'],k)
            video.observe(encoded,movie,zones,tag['side'],k)
    assert left.hexdigest()==a['export']['rgb'] and right.hexdigest()==b['export']['rgb']
    assert [metadata(path)[1] for path in (base,dest)]==[h,j]
    out=dict(frames=n,control=h,lit=j,mp4=b['export']['mp4'],audio=audio_hash(track),
             packets=len(track[1]),samples=2400*n,png=png.summary(),h264=video.summary())
    print(json.dumps(out,allow_nan=False,sort_keys=True))
    validate(out['png'],False)
    validate(out['h264'],True)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('nex','night','square','base','dest'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    audit(a.nex.resolve(),a.night,a.square,a.base,a.dest)
