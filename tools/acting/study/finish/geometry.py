"""Check lateral motion on real rigs. Only outputs geometry diagnostics."""
from pathlib import Path
import json,subprocess,sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from panorama import View
from parallax import smooth

candidate=Path(__file__).with_name('mechon.nex')

def motion(turns,mode):
    info=subprocess.check_output([exe,mode,candidate,str(len(turns)),*map(str,turns)],timeout=15)
    track=np.array(list(map(float,info.splitlines())))
    assert track.shape==turns.shape and np.isfinite(track).all() and abs(track).max()<.05
    return track

def probe(night,take,annotated):
    view=View(exe,Path(night),Path(take),[0,0,0])
    m=view.model
    head=m.head
    a,b=view.eyes
    d=b[0]-a[0]
    u=abs(head.x-(a[0]+b[0])/2)/d
    v=(head.y-(a[1]+b[1])/2)/d
    # A broad envelope around the matte allows neighbouring sky pixels
    # to follow a displaced filament without pinning its transparency.
    near=cv2.GaussianBlur(view.plate.alpha[::2,::2],(0,0),.054*d)
    support=smooth((near-.025)/.38)
    border=np.minimum(head.x,512-head.x)
    envelope=support*smooth((u-1.42)/.42)*smooth((border-2)/32)
    envelope*=smooth((v+.42)/.90)*smooth((1.94-v)/.60)
    turns=view.turns
    spring=motion(turns,'run')
    assert np.max(abs(motion(turns,'interpret')-spring))<1e-8
    assert np.max(abs(motion(-turns,'run')+spring))<1e-8
    anchor=.107*np.sin(np.deg2rad(turns.astype(float)))
    assert not envelope[(u<=1.35)|(v>=2)].any()
    corr=[np.corrcoef(anchor[:-4],spring[i:i+len(anchor)-4])[0,1] for i in range(5)]
    assert np.argmax(corr) in (1,2)
    target=(head.x>=404)&(head.x<474)&(head.y>=251)&(head.y<342)&(view.plate.alpha[::2,::2]>.60)
    lo,hi,maximum=1.,1.,0.
    tip,static=[],[]
    for yaw,lag,distance in zip(turns,view.motion,spring,strict=True):
        before=m.delta(yaw,lag)
        dx=envelope*d*distance
        x=head.x+before+dx
        scale=np.diff(x,axis=1)/2
        lo=min(lo,float(scale.min()))
        hi=max(hi,float(scale.max()))
        assert x.min()>=0 and x.max()<=512 and scale.min()>.12
        maximum=max(maximum,float(abs(dx).max()))
        if target.any():
            static.append(float(np.median(before[target])))
            tip.append(float(np.median((before+dx)[target])))
    out=dict(frames=len(turns),peak_px=maximum,min_scale=lo,max_scale=hi,
             phase_frames=int(np.argmax(corr)),correlation=list(map(float,corr)))
    if annotated:
        out.update(cells=int(target.sum()),before_px=static[76]-static[28],after_px=tip[76]-tip[28])
        assert abs(out['before_px'])<1 and -6<=out['after_px']<=-3,out
    return out

if not __debug__ or len(sys.argv)!=8:
    raise SystemExit('expected NEX and night/take pairs for Ines, Luz and Eli with assertions')
exe=Path(sys.argv[1]).resolve()
print(json.dumps([probe(*sys.argv[k:k+2],k==2) for k in (2,4,6)],allow_nan=False))
