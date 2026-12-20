"""Hold out the return shot. Compare cheek markings in material space, without a detector."""
import argparse
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from lumen_eyes import Geometry,Image,control,digest,m
from chart import full
from creator_rgb import decode


def patches(rig):
    # One fixed grid per cheek in the eye basis, independent of all rendered pixels.
    a,b=np.array(rig['eyes'])[:,:2]
    x=b-a
    y=np.array([-x[1],x[0]])
    v,u=np.mgrid[.28:.57:31j,.26:.65:39j]
    return [(.5*(a+b)+s*u[...,None]*x+v[...,None]*y).astype('f') for s in (-1,1)]


def sample(src,q):
    return cv2.remap(src,q,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def inverse(uv,goal):
    # Independent local screen solve. Never reuse the splat weights or exposure formula.
    lo,hi=goal.min((0,1))-4,goal.max((0,1))+4
    y,x=np.nonzero(np.logical_and(uv>=lo,uv<=hi).all(2))
    assert len(y)>30
    src=np.column_stack((uv[y,x],np.ones(len(y))))
    dst=np.column_stack((x,y))
    mat=np.linalg.lstsq(src,dst,rcond=None)[0].astype('f')
    q=goal@mat[:2]+mat[2]
    for _ in range(6):
        q+=np.clip((goal-sample(uv,q))@mat[:2],-3,3)
    valid=(np.linalg.norm(goal-sample(uv,q),axis=-1)<.25)
    valid&=((q>=2)&(q<np.array(uv.shape[:2][::-1])-3)).all(2)
    # Mask neighbours of a bad inverse to prevent a blur crossing the boundary.
    return q,cv2.erode(valid.astype('uint8'),np.ones((7,7),'uint8')).astype(bool)


def response(image,grid):
    raw=sample(image,grid)
    return cv2.GaussianBlur(raw,(0,0),.8)-cv2.GaussianBlur(raw,(0,0),3.)


def correlation(a,b):
    a,b=a.astype(float)-a.mean(),b.astype(float)-b.mean()
    norm=np.linalg.norm(a)*np.linalg.norm(b)
    assert norm>1e-8
    return float((a@b)/norm)


def measure(nex,ctrl,cache,previous,current,decoded=None):
    original,specs,rows,_=control(nex,ctrl)
    dirs=[previous/'turn',current/'turn']
    records=[m.manifest(p/'result.json') for p in dirs]
    before,after=[d['identity'] for d in records]
    p=after['continuity']
    assert p['skin'] and p['control']==digest(ctrl/'result.json')
    assert before['continuity']['parent']==p['parent'] and not before['continuity'].get('skin')
    assert after==dict(before,continuity=p)
    assert after['lumen']['actor']==after['take']['job']['pair'][0]
    views=records[1]['material']['views']
    assert all(0<=k<82 for k in views) and len(set(views))==len(views)==7
    assert np.all(rows[146:211,0]==0) and abs(rows[210,1])<=5
    assert records[0]['frames'][210]['sha256']==records[1]['frames'][210]['sha256']
    for side,d in enumerate(dirs):
        assert digest(d/'film.mp4')==records[side]['exports']['film.mp4']
        if decoded:
            decode(d/'film.mp4',decoded[side],146,209)
    def frame(side,k):
        # Always hold the anchor fixed, including across codecs.
        raw=k==210 or not decoded
        path=(dirs if raw else decoded)[side]/f'frame_{k:03d}.png'
        if raw:
            assert digest(path)==records[side]['frames'][k]['sha256']
        with Image.open(path) as im:
            return np.asarray(im.convert('L'),dtype='f')
    chart=Geometry(nex,cache,original['identity'],specs,0,after['lumen']['subject'])
    try:
        results=[]
        last={}
        steps=[]
        target=frame(0,210)
        goals=patches(chart.rig)
        ref=full(chart.sample(rows[210])[...,2:4])
        keys=[]
        for goal in goals:
            q,ok=inverse(ref,goal)
            keys.append((response(target,q),ok))
        for k in range(146,210):
            if abs(rows[k,1])<15:
                continue
            uv=full(chart.sample(rows[k])[...,2:4])
            imgs=[frame(i,k) for i in (0,1)]
            for cheek,goal in enumerate(goals):
                base,ok=keys[cheek]
                q,seen=inverse(uv,goal)
                selected=ok&seen
                assert selected.sum()>=.80*selected.size,(k,cheek,selected.sum())
                maps=[response(img,q) for img in imgs]
                values=[band[selected] for band in maps]
                results.append([k,cheek,int(selected.sum()),
                                *[correlation(base[selected],v) for v in values],
                                *[float(v.std()) for v in values],
                                *[float(np.mean(abs(v-base[selected]))) for v in values]])
                if cheek in last:
                    tick,valid,prior=last[cheek]
                    if tick==k-1:
                        joint=valid&selected
                        steps.append([k,cheek,int(joint.sum()),
                                      *[float(np.mean(abs(a[joint]-b[joint])))
                                        for a,b in zip(maps,prior)]])
                last[cheek]=k,selected,maps
        assert len(results)==92
        assert len(steps)==90
    finally:
        chart.close()
    return dict(actor=after['lumen']['actor'],videos=[d['exports']['film.mp4'] for d in records],
                anchor=210,views=views,medium='mp4' if decoded else 'png',
                mean=np.array(results)[:,3:].mean(0).tolist(),rows=results,
                motion=np.array(steps)[:,3:].mean(0).tolist(),steps=steps)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('nex','control','cache','previous','current'):
        p.add_argument(key,type=Path)
    p.add_argument('--delivery',action='store_true',help='decode both MP4s and retain the same PNG anchor')
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        decoded=None
        if a.delivery:
            decoded=[Path(tmp)/n for n in ('before','after')]
            for path in decoded:
                path.mkdir()
        print(json.dumps(measure(a.nex.resolve(),a.control,a.cache,a.previous,a.current,decoded),
                         separators=(',',':'),allow_nan=False))
