"""Measure a directed actor in wide PNGs, select the shutter instant in NEX."""
from bisect import bisect_right
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image
from panorama import full, regular, require

PROGRAM=Path(__file__).with_name('shutter.nex')


def select(exe,rows,mode='run'):
    with tempfile.TemporaryDirectory() as td:
        (Path(td)/'eyes.json').write_text(json.dumps(rows,allow_nan=False))
        raw=subprocess.check_output([exe,mode,PROGRAM],cwd=td,timeout=30)
    indices=list(map(int,raw.split()))
    require(len(indices)==len(rows) and all(0<=j<len(row) for j,row in zip(indices,rows)),
            'invalid NEX shutter decision')
    return indices


def windows(n,beats,cuts):
    # Do not borrow a more flattering expression from a neighbouring beat or set.
    for i,k in enumerate(beats):
        left=(k+beats[i-1])//2+1 if i else 0
        right=(k+beats[i+1])//2 if i+1<len(beats) else n-1
        yield [j for j in range(max(left,k-8),min(right,k+8)+1)
               if bisect_right(cuts,j)==bisect_right(cuts,k)]


def eyes(view,folder,frame):
    k=frame['tick']
    path=regular(folder/f'frame_{k:03d}.png',frame['sha256'])
    with Image.open(path,formats=['PNG']) as im:
        require(im.mode=='RGB' and im.size==(896,504),'invalid candidate')
        gray=np.asarray(im.convert('L'),dtype=np.float32)
    view.mask(k)  # bind projected coordinates to the recorded UV field
    uv=view.model.project(view.turns[k],view.motion[k])[0]
    u,v=full(uv).transpose(2,0,1)
    values=[]
    for x,y,w,h,angle in view.eyes:
        c,s=np.cos(angle),np.sin(angle)
        yy,xx=np.nonzero((((u-x)*c+(v-y)*s)/(1.15*w))**2+
                         (((v-y)*c-(u-x)*s)/(1.2*h))**2<=1)
        xx+=view.camera['x']
        require(len(xx)>24 and xx.min()>0 and yy.min()>0 and xx.max()<895 and yy.max()<503,
                'eye not visible in wide frame')
        samples=gray[yy,xx]
        dx=gray[yy,xx+1]-gray[yy,xx-1]
        dy=gray[yy+1,xx]-gray[yy-1,xx]
        # A quantile over the aperture, not the brightest glint or the scenery.
        edge=np.percentile(np.hypot(dx,dy)/2,80)
        span=np.ptp(np.percentile(samples,[5,95]))
        clip=np.mean((samples<=4)|(samples>=251))
        values.extend(round(float(q),5) for q in (edge,span,clip))
    return values


def choose(view,folder,wide):
    plan=view.doc['plan']
    beats=plan['beats']
    cuts=wide['request'].get('journey',{}).get('cuts',[])
    groups=[]
    for i,ticks in enumerate(windows(view.n,beats,cuts)):
        target=plan['turns'][i]
        group=[]
        for k in ticks:
            turn=view.turns[k]
            error=abs(turn-target)
            speed=max(abs(turn-q) for q in view.turns[max(0,k-1):k+2])
            group.append([k-beats[i],view.lids[k],float(error),float(speed),
                          *eyes(view,folder,wide['frames'][k])])
        groups.append(group)
    picks=select(view.exe,groups)
    return [dict(beat=b,tick=b+rows[j][0],rows=rows,
                 review=rows[j][1]>.18 or rows[j][2]>2.5)
            for b,rows,j in zip(beats,groups,picks,strict=True)]
