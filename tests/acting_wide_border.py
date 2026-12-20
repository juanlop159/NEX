"""Pair an untouched wide film and its optional crown cleanup, independently of the lens."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from acting_movie import read,sha
from acting_wide_identity import audit as identity_audit,pixels
from acting_wide_export import audit as export_audit
from performance import identity,matte,rigged_head
from backdrop import Backdrop
from transport import Volume
from nocturne import full

SIZE=(896,504)
BAND=56
# An edge cleanup affecting over 1% of any image warrants review.
LIMIT=SIZE[0]*SIZE[1]//100


def stamp(recipe):
    return hashlib.sha256(json.dumps(recipe,sort_keys=True,separators=(',',':'),
                                     allow_nan=False).encode('ascii')).hexdigest()


def difference(old,new,shift,k):
    assert np.array_equal(old[BAND:],new[BAND:]),('outside crown',k)
    y,x=np.nonzero(np.any(old[:BAND]!=new[:BAND],axis=2))
    assert len(x)<=LIMIT,('excessive cleanup',k,len(x))
    x=x-shift
    assert ((0<=x)&(x<512)).all(),('outside actor',k)
    return y,x


def audit(exe,night,take,base,wide):
    src=read(take/'result.json')
    control,variant=[read(d/'result.json') for d in (base,wide)]
    recipe=control['request']
    assert recipe['version']=='nex-wide-plan/1' and recipe['borde'] is False
    assert variant['request']['borde'] is True and variant['request']==dict(recipe,borde=True)
    assert recipe['source']==sha(night/'result.json') and recipe['film']==sha(take/'result.json')
    assert recipe['fps']==20 and tuple(recipe['size'])==SIZE and recipe['unet']==0
    assert recipe['camera']==control['camera']==variant['camera']
    assert control['version']==variant['version']=='nex-panorama/1'
    assert control['unet']==variant['unet']==0 and control['preview'] is variant['preview'] is False
    n=recipe['frames']
    assert n==src['plan']['frames']==len(control['frames'])==len(variant['frames'])
    original=take/'film.mp4'
    assert sha(original)==src['exports']['film.mp4']
    # The base audit already verifies projected eyes, mouth and the opaque
    # actor against each source PNG. The inverse head map preserves height.
    baseline=identity_audit(exe,night,take,base)
    meta,_,face,_,scene,target=identity(SimpleNamespace(nex=exe,source=night))
    assert all(y-1.25*h>BAND for x,y,w,h,r in src['iris']['apertures'])
    _,y,r,_=target[2]['mouth']
    assert y-r>BAND
    actor=night/'assets/actor/subject.png'
    head,protect=rigged_head(target[2],matte(exe,scene))
    model=Volume(head,protect,actor)
    alpha=Backdrop(night/'assets',face['rig'],meta['contour']).alpha
    # Necessary support only. No calls to the cleanup implementation or
    # its classifier. A dark break in a column blocks further penetration.
    with Image.open(actor,formats=['PNG']) as photo:
        connected=np.minimum.accumulate(np.asarray(photo.convert('L')),axis=0)>112
    bounds=connected.astype('f')
    shift=baseline['shift']
    first,second=stamp(recipe),stamp(variant['request'])
    counts=[]
    bottom=-1
    for k,(a,b,f) in enumerate(zip(control['frames'],variant['frames'],src['frames'],strict=True)):
        assert a['tick']==b['tick']==f['tick']==k
        assert a['input']==b['input']==f['sha256']
        assert a['camera']==first and b['camera']==second
        old,new=pixels(base,a,SIZE),pixels(wide,b,SIZE)
        yy,xx=difference(old,new,shift,k)
        counts.append(len(xx))
        if not len(xx):
            continue
        bottom=max(bottom,int(yy.max()))
        uv,_,_=model.project(f['signal'][4],np.array(src['volume']['motion'][k]))
        assert hashlib.sha256(uv.tobytes()).hexdigest()==src['volume']['maps'][str(k)]
        coords=full(uv)[yy,xx].reshape(-1,1,2)-.5
        for support in (bounds,alpha):
            hits=cv2.remap(support,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            assert (hits>0).all(),('outside top-connected foreground',k)
    assert any(counts),'empty cleanup: no changed PNG pixels'
    for folder,doc in ((base,control),(wide,variant)):
        assert doc['export']==export_audit(folder,original,n)
    return dict(frames=n,changed_frames=sum(c>0 for c in counts),unchanged_frames=counts.count(0),
                changed_pixels=sum(counts),peak_pixels=max(counts),peak_limit=LIMIT,last_row=bottom,
                outside=0,eyes=baseline['eye_pixels'],mouth=baseline['mouth_pixels'],
                closed=baseline['closed'],aac_packets=variant['export']['packets'])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('nex','night','take','base','wide'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(*(v.resolve() for v in vars(args).values())),separators=(',',':')))
