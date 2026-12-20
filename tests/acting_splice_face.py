"""Compare projected skin texture in synthetic NEX stills, not biometric identity.

Usage: python3 tests/acting_splice_face.py EXE NIGHT TAKE WIDE_PNG TICK ...
Supply distinct performances of a shared portrait and at least one different
portrait. Source labels come from validated take receipts, never filenames.
The image under test is deliberately an external RGB PNG, e.g. a decoded frame.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from acting_movie import sha
from panorama import View,full,regular

# Coordinates relative to the line between the eye centres. Neither eyelids
# nor lips belong to these probes, even if actor expression changes.
REGIONS={'forehead':(-.27,.27,-.70,-.43), 'bridge':(-.105,.105,-.04,.395),
         'left':(-.66,-.35,.225,.505), 'right':(.35,.66,.225,.505)}


def grids(view,k):
    """Invert the actual rendered lookup per scanline, including camera shift."""
    coverage=view.mask(k)
    uv=full(view.model.project(view.turns[k],view.motion[k])[0])
    x=np.arange(512,dtype='f')
    assert np.all(np.diff(uv[:,2:-2,0],axis=1)>0)
    pos=np.stack([np.interp(x+.5,row,x) for row in uv[:,:,0]]).astype('f')
    a,b=np.asarray(view.eyes,dtype='f')[:,:2]
    mid=(a+b)*.5-.5
    dx,dy=b-a
    assert dx>0 and np.hypot(dx,dy)>48
    out={}
    for name,(l,r,t,bottom) in REGIONS.items():
        v,u=np.mgrid[t:bottom:1/112,l:r:1/112].astype('f')
        neutral=np.stack((mid[0]+u*dx-v*dy,mid[1]+v*dx+u*dy),axis=-1)
        assert neutral.min()>2 and neutral.max()<509
        screen=cv2.remap(pos,neutral,None,cv2.INTER_LINEAR)
        grid=np.stack((screen,neutral[:,:,1]),axis=-1)
        assert np.min(cv2.remap(coverage,grid,None,cv2.INTER_LINEAR))>.99,'exposed background'
        # A subpixel round-trip check catches flipped or shifted coordinates.
        back=cv2.remap(uv,grid,None,cv2.INTER_LINEAR)
        assert np.max(abs(back-(neutral+.5)))<.15,'registration failed'
        grid[:,:,0]+=view.camera['x']
        assert grid.min()>0 and grid[:,:,0].max()<895 and grid[:,:,1].max()<503
        out[name]=grid
    return out


def feature(image,grid):
    patch=cv2.remap(image,grid,None,cv2.INTER_LINEAR)
    # Suppress sensor-scale noise and slow light gradients separately.
    fine=cv2.GaussianBlur(patch,(0,0),.85)
    band=fine-cv2.GaussianBlur(fine,(0,0),4.6)
    centered=band.astype('d')-band.mean(dtype='d')
    sigma=np.sqrt(np.mean(centered**2))
    assert sigma>.01,'missing texture'
    trimmed=np.clip(centered/sigma,-2.5,2.5)
    z=trimmed-trimmed.mean()
    return z/np.linalg.norm(z)


def compare(a,b):
    zones={name:float(np.sum(a[name]*b[name])) for name in REGIONS}
    median=float(np.median(list(zones.values())))
    return dict(regions=zones,median=median,accepted=median>.55 and min(zones.values())>0)


def collect(exe,night,take,photo,k,anchor=None):
    view=View(exe,night,take,[0,0,0])
    assert 0<=k<view.n
    with Image.open(regular(photo),formats=['PNG']) as pic:
        assert pic.size==(896,504) and pic.mode=='RGB'
        image=cv2.cvtColor(np.asarray(pic),cv2.COLOR_RGB2GRAY).astype('f')
    if anchor is not None:
        old=view.camera['x']
        assert (old<=anchor<=0 or 384<=anchor<=old) and abs(anchor-old)%32==0
        view.camera=dict(view.camera,x=anchor)
    grid=grids(view,k)
    def extract(img):
        return {name:feature(img,g) for name,g in grid.items()}
    ref=extract(image)
    # A global exposure change should survive. Deliberately reverse the
    # texture inside one small cheek rectangle of the actual wide image.
    gain=compare(ref,extract(.8*image+13.))
    assert min(gain['regions'].values())>.999
    altered=image.copy()
    pts=grid['left'].reshape(-1,2)
    x,y=np.floor(pts.min(0)).astype(int)
    r,b=np.ceil(pts.max(0)).astype(int)+1
    altered[y:b,x:r]=255-altered[y:b,x:r]
    bad=extract(altered)
    control=compare(ref,bad)
    assert control['regions']['left']<-.99 and not control['accepted']
    assert min(v for n,v in control['regions'].items() if n!='left')>.999
    receipt=dict(actor=view.doc['stages'][0]['image'],scene=view.doc['stages'][2]['image'],
                 take=view.movie,line=view.doc['plan']['line'],photo=sha(photo),tick=k,
                 yaw=float(view.turns[k]),exposure=gain,local_inversion=control)
    return receipt,ref,bad


def audit(exe,records,anchors=None):
    groups=list(records)
    shifts=anchors if anchors is not None else [None]*len(groups)
    samples=[collect(exe,Path(n),Path(t),Path(p),int(k),x)
             for (n,t,p,k),x in zip(groups,shifts,strict=True)]
    pairs=[]
    pos=[]
    neg=[]
    for i,j in combinations(range(len(samples)),2):
        a,fa,_=samples[i]
        b,fb,bad=samples[j]
        same=a['actor']==b['actor']
        if same and a['line']==b['line']:
            continue
        result=compare(fa,fb)
        if same:
            result['corrupted']=compare(fa,bad)
        pairs.append(dict(i=i,j=j,shared_source=same,**result))
        (pos if same else neg).append(result)
    assert pos and neg,'need a second direction and a different synthetic actor'
    margin=min(x['median'] for x in pos)-max(x['median'] for x in neg)
    passed=(all(x['accepted'] and not x['corrupted']['accepted'] for x in pos)
            and all(not x['accepted'] for x in neg) and margin>.15)
    return dict(stills=[d for d,_,_ in samples],pairs=pairs,positives=len(pos),
                negatives=len(neg),margin=margin,passed=passed)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('exe',type=Path)
    ap.add_argument('records',nargs='+',metavar='NIGHT TAKE WIDE_PNG TICK')
    ap.add_argument('--anchors',help='comma-separated screen anchors of the matched cameras')
    a=ap.parse_args()
    if not __debug__ or len(a.records)%4:
        ap.error('enable assertions and provide groups of NIGHT TAKE WIDE_PNG TICK')
    report=audit(a.exe.resolve(),zip(*[iter(a.records)]*4,strict=True),
                 list(map(int,a.anchors.split(','))) if a.anchors else None)
    print(json.dumps(report,allow_nan=False))
    if not report['passed']:
        raise SystemExit('texture continuity failed')
