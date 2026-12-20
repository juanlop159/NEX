"""Check projected actor pixels in wide edits including the independent hair pass."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from acting_movie import read,sha
from acting_wide_identity import pixels,projected
from fiber import prepare
from panorama import View,full


def audit(exe,night,square,*edits,diagnostics=()):
    v=View(exe,night,square,[0,0,0])
    field,payload=prepare(exe,night/'assets/actor/subject.png',v.plate.alpha,v.eyes)
    rig=v.model.head.rig
    count=v.doc['plan']['frames']
    shift=None
    docs=[read(folder/'result.json') for folder in edits]
    assert docs and count in (160,280) and not v.doc['preview']
    for doc in docs:
        assert doc['request']['film']==sha(square/'result.json') and doc['request']['fiber']==payload
        assert not doc['preview'] and len(doc['frames'])==count
        shift=doc['camera']['x']
        assert shift==docs[0]['camera']['x'] and -64<=shift<=448
    lo,hi=max(-shift,0),min(512,896-shift)
    fixed=[0]*len(edits)
    regions=[0,0,0]
    protected=0
    for k in range(count):
        src=v.records[k]
        assert src['tick']==k
        original=pixels(square,src,(512,512))[:504,lo:hi]
        uv,_,_=v.model.project(v.turns[k],v.motion[k])
        lookup=full(uv)
        alpha=v.mask(k)[:504,lo:hi]
        fibers=cv2.remap(field,lookup[:504,lo:hi]-.5,None,cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).any(2)
        # Only projected hair can transmit light on a fully covered pixel.
        a,b=v.eyes
        u,y=lookup[:504,lo:hi].transpose(2,0,1)
        d=b[0]-a[0]
        face=(abs(u-(a[0]+b[0])*.5)<=1.51*d)&(y>=(a[1]+b[1])*.5-1.04*d)
        assert not np.any(fibers&face),('fiber on face',k)
        retained=(alpha==1)&~fibers
        protected+=int(retained.sum())
        for i,zone in enumerate(projected(lookup,v.eyes,rig['mouth'])):
            area=int(zone.sum())
            assert area and area==int((zone[:504,lo:hi]&retained).sum()),('unprotected feature',k,i)
            regions[i]+=area
        for j,(folder,doc) in enumerate(zip(edits,docs,strict=True)):
            row=doc['frames'][k]
            assert row['tick']==k and row['input']==src['sha256']
            wide=pixels(folder,row,(896,504))
            changed=np.any(wide[:,lo+shift:hi+shift]!=original,axis=2)
            assert not np.any(changed&retained),('opaque pixel changed',k,j)
            for x,y0,right,bottom in diagnostics:
                assert lo<=x<right<=hi and 0<=y0<bottom<=504
                fixed[j]+=int(changed[y0:bottom,x-lo:right-lo].sum())
    return dict(frames=count,variants=len(edits),protected_pixels=protected,feature_pixels=regions,
                fixed_windows=fixed if diagnostics else None,changes=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('nex','night','square'):
        parser.add_argument(key,type=Path)
    parser.add_argument('edits',type=Path,nargs='+')
    a=parser.parse_args()
    if not __debug__:
        parser.error('enable assertions')
    print(json.dumps(audit(a.nex.resolve(),a.night.resolve(),a.square,*a.edits)))
