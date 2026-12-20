"""Compare --fibra with an unmodified wide take in projected actor coordinates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

from acting_movie import ROOT,read,sha
from acting_wide_border import SIZE,stamp
from acting_wide_export import audit as export_audit
from acting_wide_identity import audit as identity_audit,pixels,projected
from performance import identity,matte,rigged_head
from backdrop import Backdrop
from transport import Volume
from nocturne import full

LIMIT=SIZE[0]*SIZE[1]//20


def difference(old,new,shift,k,lookup,alpha,eyes,mouth):
    # The reference is the standard PNG, before either MP4 is compressed.
    yy,xx=np.nonzero(np.any(old!=new,axis=2))
    assert len(xx)<=LIMIT,('excessive cleanup',k,len(xx))
    if not len(xx):
        return yy
    xx-=shift
    assert ((0<=xx)&(xx<512)).all(),('outside actor',k)
    coords=lookup[yy,xx].reshape(-1,1,2)
    support=cv2.remap(alpha,coords-.5,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    assert (support>0).all(),('outside support',k)
    # Evaluate the continuous inverse projection, not a rounded sample
    # or a fixed face window. Include temples, ears and earrings.
    a,b=eyes
    d=b[0]-a[0]
    assert d>0
    u=(coords[:,0,0].astype(float)-(a[0]+b[0])*.5)/d
    v=(coords[:,0,1].astype(float)-(a[1]+b[1])*.5)/d
    assert (v<1.57).all(),('lower region',k)
    assert not ((abs(u)<=1.51)&(v>=-1.04)).any(),('protected face',k)
    for zone in projected(coords,eyes,mouth):
        assert not zone.any(),('projected feature',k)
    return yy


def audit(exe,night,take,base,fiber):
    src=read(take/'result.json')
    control,variant=[read(folder/'result.json') for folder in (base,fiber)]
    recipe=control['request']
    assert recipe['version']=='nex-wide-plan/1' and recipe['borde'] is False
    assert recipe['fiber'] is None and isinstance(variant['request']['fiber'],dict)
    assert variant['request']==dict(recipe,fiber=variant['request']['fiber'])
    assert recipe['source']==sha(night/'result.json') and recipe['film']==sha(take/'result.json')
    assert recipe['fps']==20 and tuple(recipe['size'])==SIZE and recipe['unet']==0
    assert recipe['camera']==control['camera']==variant['camera']
    assert recipe['programs']['renderer']==src['programs']
    tools=recipe['programs']['tools']
    assert {'plano','entrega','panorama.nex','panorama.py','wide_export.py','fiber.nex','fiber.py'}<=tools.keys()
    tag=variant['request']['fiber']
    assert tag['version']=='nex-fiber/1' and 0<=tag['pixels']<=512*512//14
    assert len(tag['sha256'])==64 and len(bytes.fromhex(tag['sha256']))==32
    for name,digest in tools.items():
        assert Path(name).name==name
        assert sha((ROOT if name in ('plano','entrega') else ROOT/'tools/acting')/name)==digest
    n=recipe['frames']
    assert n==src['plan']['frames']==len(control['frames'])==len(variant['frames'])
    for doc in (control,variant):
        assert doc['version']=='nex-panorama/1' and doc['unet']==0 and doc['preview'] is False
        reused=doc['reused']
        assert len(set(reused))==len(reused) and all(type(k) is int and 0<=k<n for k in reused)
    original=take/'film.mp4'
    assert sha(original)==src['exports']['film.mp4']
    # The strict reference check recomputes the direction, projected
    # silhouettes, eye registration and motion, including all closed lids.
    baseline=identity_audit(exe,night,take,base)
    meta,_,face,_,scene,target=identity(SimpleNamespace(nex=exe,source=night))
    head,protect=rigged_head(target[2],matte(exe,scene))
    model=Volume(head,protect,night/'assets/actor/subject.png')
    alpha=Backdrop(night/'assets',face['rig'],meta['contour']).alpha
    eyes=src['iris']['apertures']
    first,second=stamp(recipe),stamp(variant['request'])
    counts=[]
    rows=[]
    for k,(a,b,f) in enumerate(zip(control['frames'],variant['frames'],src['frames'],strict=True)):
        assert type(b['tick']) is int and a['tick']==b['tick']==f['tick']==k
        assert a['input']==b['input']==f['sha256']
        assert a['camera']==first and b['camera']==second
        assert a['visibility']['before']==b['visibility']['before']
        for record in (a,b):
            for side in ('before','after'):
                for metric in ('area','contrast','focus'):
                    value=record['visibility'][side][metric]
                    assert (value is None and metric!='area') or 0<=value<=1
        old,new=pixels(base,a,SIZE),pixels(fiber,b,SIZE)
        uv,_,step=model.project(f['signal'][4],np.array(src['volume']['motion'][k]))
        assert step==f['step'] and hashlib.sha256(uv.tobytes()).hexdigest()==src['volume']['maps'][str(k)]
        yy=difference(old,new,baseline['shift'],k,full(uv),alpha,eyes,target[2]['mouth'])
        counts.append(len(yy))
        if len(yy):
            rows.extend([int(yy.min()),int(yy.max())])
    if not tag['pixels']:
        assert not any(counts)
    for folder,doc in ((base,control),(fiber,variant)):
        assert doc['export']==export_audit(folder,original,n)
    changed=[k for k,count in enumerate(counts) if count]
    return dict(frames=n,changed_frames=len(changed),unchanged_frames=counts.count(0),
                empty=not changed,changed_pixels=sum(counts),peak_pixels=max(counts),peak_limit=LIMIT,
                first_frame=min(changed,default=None),last_frame=max(changed,default=None),
                first_row=min(rows,default=None),last_row=max(rows,default=None),
                outside=0,eyes=baseline['eye_pixels'],mouth=baseline['mouth_pixels'],
                closed=baseline['closed'],aac_packets=variant['export']['packets'])


def self_test():
    # In-memory signed shifts. Flip one bit in one channel, including at
    # the exact boundaries. The last case exceeds the limit by one pixel.
    old=np.zeros((SIZE[1],SIZE[0],3),np.uint8)
    new=old.copy()
    lookup=np.indices((512,512),dtype='f')[::-1].transpose(1,2,0)+.5
    alpha=np.ones((512,512),'f')
    alpha[200,14]=0
    eyes=[(200.5,180.5,20,6,0),(300.5,180.5,20,6,0)]
    mouth=(250.5,280.5,38,0)
    shift=384
    def check():
        return difference(old,new,shift,0,lookup,alpha,eyes,mouth)
    assert not len(check())
    for shift in (-64,384):
        new[200,shift+98,1]=1
        assert check().tolist()==[200]
        new.fill(0)
    # A lateral pixel on screen maps back into the face during a turn.
    lookup[170,90,0]=108.5
    cases=[('eye',200,180,'protected face'),('earring',401,230,'protected face'),
           ('forehead',250,76,'protected face'),('turn',90,170,'protected face'),
           ('collar',470,337,'lower region'),('gap',14,200,'outside support'),
           ('offscreen',-1,200,'outside actor'),('area',0,0,'excessive cleanup')]
    for case,x,y,error in cases:
        if case=='area':
            new[:,shift:,0].flat[:LIMIT+1]=1
        else:
            new[y,x+shift,0]=1
        try:
            check()
        except AssertionError as exc:
            assert exc.args[0][0]==error,(case,exc)
        else:
            raise AssertionError('accepted '+case)
        new.fill(0)
    return dict(refusals=[row[0] for row in cases],empty=True,allowed=2)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    if sys.argv[1:]==['--self-test']:
        result=self_test()
    else:
        parser=argparse.ArgumentParser(description=__doc__)
        for name in ('nex','night','take','base','fiber'):
            parser.add_argument(name,type=Path)
        args=parser.parse_args()
        result=audit(*(v.resolve() for v in vars(args).values()))
    print(json.dumps(result,separators=(',',':')))
