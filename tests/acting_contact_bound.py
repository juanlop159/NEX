"""Bound the last spatial edit even when the decoder changes the entire frame."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from acting_movie import ROOT,read,sha
from contact import confine


def attack():
    rng=np.random.default_rng(153)
    y,x=np.mgrid[0:512,0:512].astype('f')+.5
    for angle in (-25,-15,0,17,25):
        for roll in (-.11,.09):
            # Deliberately move the actor AND change the scale of the mouth.
            r=36+angle/5
            dx=90*np.sin(np.deg2rad(angle))
            pos=(228,235,r,roll)
            field=np.stack([x-dx,y],axis=2)
            before=rng.random((512,512,3),dtype=np.float32)
            result=before.copy()
            other=before+.07
            confine(result,other,field,pos)
            u=(field[:,:,0]-pos[0])/r
            v=(field[:,:,1]-pos[1])/r
            protected=(abs(u)>=1.7)|(v<=-.44)|(v>=1.41)
            core=(abs(u)<1)&(v>.07)&(v<.9)
            assert np.array_equal(result[protected],before[protected])
            assert np.array_equal(result[core],other[core])
            assert ((result>before)&(result<other)).any()
            assert np.all((result>=before)&(result<=other))
    return 10


def inspect(old,new):
    a,b=map(lambda d:read(d/'result.json'),(old,new))
    assert a['programs']==b['programs'] and a['source']==b['source']
    assert 'matiz' not in a and 'matiz' in b and len(a['frames'])==len(b['frames'])==280
    leaks=[]
    margins=[]
    observed={}
    for i,(f,g) in enumerate(zip(a['frames'],b['frames'],strict=True)):
        assert i==f['tick']==g['tick'] and f['signal']==g['signal']
        def pixels(d,row):
            path=d/f'frame_{i:03d}.png'
            assert sha(path)==row['sha256']
            with Image.open(path) as im:
                return np.array(im,dtype=np.int16)
        error=np.max(abs(pixels(old,f)-pixels(new,g)),axis=2)
        cx=262+round(90*np.sin(np.deg2rad(f['signal'][4])))
        y,x=np.nonzero(error)
        if len(x):
            margin=min(x.min()-cx+80,80-x.max()+cx,y.min()-236,321-y.max())
            margins.append(int(margin))
            if margin<0:
                invalid=(abs(x-cx)>80)|(y<236)|(y>321)
                yy,xx=y[invalid],x[invalid]
                m=error[yy,xx].argmax()
                leaks.append([i,len(xx),int(xx[m]),int(yy[m]),int(error[yy[m],xx[m]])])
        if i in (152,153,154):
            observed[i]=dict(x=[int(x.min()),int(x.max())],y=[int(y.min()),int(y.max())],
                             changed=len(y),centre=cx)
    info=dict(frames=280,leaks=leaks,margin=min(margins),turn=observed)
    print(json.dumps(info),flush=True)
    assert not leaks,('outside projected mouth',leaks[:3])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pair',type=Path,nargs='*')
    args=p.parse_args()
    if not args.pair:
        print(json.dumps(dict(turns=attack())))
    else:
        assert len(args.pair)==2
        inspect(*args.pair)
