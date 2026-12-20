"""Verify a wide take against the original portrait, pose, and directed RGB frames."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from acting_movie import read,sha,picture
from performance import identity,compile_take,matte,rigged_head,fingerprint
from backdrop import Backdrop
from registration import register
from transport import Volume,response
from nocturne import full


def pixels(folder,record,size):
    path=picture(folder,record['tick'])
    assert not path.is_symlink() and sha(path)==record['sha256'],path.name
    with Image.open(path,formats=['PNG']) as image:
        assert image.mode=='RGB' and image.size==size
        return np.asarray(image)


def projected(lookup,apertures,mouth):
    # Follow the support of both glints and lids, including the fully
    # closed frames. A screen-aligned crop misses the eye during a turn.
    u,v=lookup.transpose(2,0,1)
    for x,y,w,h,_ in apertures:
        yield (abs(u-x)<1.35*w)&(abs(v-y)<1.25*h)
    x,y,w,roll=mouth
    c,s=np.cos(roll),np.sin(roll)
    along=(u-x)*c+(v-y)*s
    across=(v-y)*c-(u-x)*s
    yield along**2+4*across**2<w**2


def audit(exe,night,take,wide):
    src=read(take/'result.json')
    dst=read(wide/'result.json')
    assert dst['version']=='nex-panorama/1' and dst['unet']==0
    assert src['version']=='nex-directed/1' and not src['preview']
    assert src['eyelid'] and src['reflections'] and src['volume'] and src['iris']
    assert src['source']==sha(night/'result.json') and src['programs']==fingerprint(exe)
    meta,stages,face,alignment,scene,target=identity(SimpleNamespace(nex=exe,source=night))
    assert meta['contour']['applied'] and src['stages']==stages
    assert src['alignment']==alignment and all(src[k]==meta[k] for k in ('parent','rain','side'))
    actor=night/'assets/actor/subject.png'
    rig=target[2]
    _,_,iris=register(exe,actor,rig,face['style'],alignment)
    assert src['iris']==iris and len(iris['apertures'])==2
    plan,timing,controls,signals,cue=compile_take(exe,src['plan']['line'],meta['side'],meta['seed'],meta['rain'])
    n=plan['frames']
    assert n in (160,280) and len(src['frames'])==n
    assert src['plan']==plan and src['timing']==timing and cue==read(take/'cue.json')
    shift=dst['camera']['x']
    assert type(shift) is int and -64<=shift<=448
    ticks=[f['tick'] for f in dst['frames']]
    assert all(type(k) is int and 0<=k<n for k in ticks) and len(set(ticks))==len(ticks)
    if dst['preview'] is True:
        assert 1<=len(ticks)<=16
    else:
        assert dst['preview'] is False and ticks==list(range(n))
    assert set(wide.glob('frame_*.png'))=={picture(wide,k) for k in ticks}
    head,protect=rigged_head(rig,matte(exe,scene))
    model=Volume(head,protect,actor)
    turns=signals[:,4]
    lag=response(exe,turns)[:-1]
    maps=src['volume']['maps']
    assert dict(model.audit(turns[:-1],lag),maps=maps)==src['volume']
    alpha=Backdrop(night/'assets',face['rig'],meta['contour']).alpha
    lo,hi=max(-shift,0),min(512,896-shift)
    counts=[0,0,0]
    total=0
    closed=[]
    for record in dst['frames']:
        k=record['tick']
        original=src['frames'][k]
        assert original['tick']==k and original['signal']==signals[k].tolist()
        assert original['controls']==controls[k].tolist()
        if controls[k,8]>=.86:
            closed.append(k)
        uv,_,step=model.project(turns[k],lag[k])
        assert step==original['step'] and step>.12
        assert hashlib.sha256(uv.tobytes()).hexdigest()==maps[str(k)]
        lookup=full(uv)
        opacity=cv2.remap(alpha,lookup-.5,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        retained=opacity[:504,lo:hi]==1
        before=pixels(take,original,(512,512))[:504,lo:hi]
        after=pixels(wide,record,(896,504))[:,lo+shift:hi+shift]
        changed=np.any(before!=after,axis=2)
        for j,zone in enumerate(projected(lookup,iris['apertures'],rig['mouth'])):
            visible=zone[:504,lo:hi]
            area=int(visible.sum())
            assert area>0 and area==zone.sum(),('clipped feature',k,j)
            assert not np.any(visible&~retained),('exposed feature',k,j)
            assert not np.any(visible&changed),('changed feature',k,j)
            counts[j]+=area
        assert not np.any(changed&retained),('changed opaque actor',k)
        total+=int(retained.sum())
    return dict(frames=len(ticks),shift=shift,iris=iris['status'],closed=closed,
                yaw=[float(turns[ticks].min()),float(turns[ticks].max())],
                eye_pixels=counts[:2],mouth_pixels=counts[2],opaque_pixels=total,changes=0)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('nex','night','take','wide'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.nex.resolve(),args.night.resolve(),args.take.resolve(),args.wide.resolve()),
                     separators=(',',':')))
