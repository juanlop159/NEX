"""Follow marked studio gaps through a turn and compare their RGB to the unobstructed plate."""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from acting_movie import read,sha
from acting_wide_identity import pixels
from panorama import View,Lens,expose,full,rgb8


def track(exe,night,take,old,new,boxes):
    orig,variant=[read(d/'result.json') for d in (old,new)]
    v=View(exe,night,take,variant['request']['focus'])
    for doc in (orig,variant):
        assert doc['request']['film']==v.movie and doc['request']['source']==v.source
        assert doc['camera']==v.camera and not doc['preview'] and len(doc['frames'])==v.n
    assert orig['request']['borde'] and variant['request']['fiber']
    lens=Lens(v)
    with Image.open(night/'assets/actor/subject.png') as im:
        photo=np.asarray(im).astype('f')
    on=np.zeros((512,512),bool)
    for x0,y0,x1,y1 in boxes:
        assert 0<=x0<x1<=512 and 0<=y0<y1<=504
        on[y0:y1,x0:x1]=True
    mask=on&(photo.mean(2)>182)&(np.ptp(photo,2)<34)&(v.plate.alpha>.08)
    # Keep the same samples throughout the shot, including the extremes.
    # The head model changes x while preserving the vertical coordinate.
    y,x=np.nonzero(mask)
    assert len(x)>0,'no marked highlights'
    positions=[]
    for k in range(v.n):
        dx=full(v.model.delta(v.turns[k],v.motion[k]))
        positions.append((x+dx[y,x]).astype('f'))
    positions=np.stack(positions)
    keep=(positions.min(0)>=max(0,-lens.x))&(positions.max(0)<=min(511,895-lens.x))
    y=y[keep].astype('f')
    assert len(y)>0
    diff=[]
    for k,xx in enumerate(positions[:,keep]):
        camera=np.stack([xx+lens.x,y],axis=1)[:,None]
        def at(rgb):
            return cv2.remap(rgb,camera,None,cv2.INTER_LINEAR).reshape(-1,3).astype('f')
        open_sky=lens.base.copy()
        if v.rain is not None:
            water=np.zeros_like(v.plate.background)
            expose(water,v.rain[k],float(v.signals[k,2]),None)
            open_sky[:,lens.region]+=water[:504,lens.square]
        plate=at(rgb8(np.maximum(open_sky,0)**(1/2.2)))
        pair=[]
        for folder,doc in ((old,orig),(new,variant)):
            assert doc['frames'][k]['tick']==k
            pair.append(at(pixels(folder,doc['frames'][k],(896,504)))-plate)
        diff.append(pair)
    err=np.stack(diff)
    mean=np.abs(err).mean((0,2,3),dtype=float)
    temporal=np.abs(np.diff(err,axis=0)).mean((2,3),dtype=float)
    assert np.isfinite(temporal).all()
    return dict(frames=v.n,marks=len(y),boxes=boxes,original=sha(old/'result.json'),
                changed=sha(new/'result.json'),rgb_mae=mean.tolist(),
                temporal_mae=temporal.mean(0).tolist(),max_transition=temporal.max(0).tolist(),
                worst_frame=(temporal.argmax(0)+1).tolist())


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('exe','night','take','old','new'):
        p.add_argument(name,type=Path)
    p.add_argument('--box',nargs=4,type=int,action='append',required=True)
    a=p.parse_args()
    data=track(a.exe.resolve(),a.night,a.take,a.old,a.new,a.box)
    print(json.dumps(data,separators=(',',':'),allow_nan=False))
