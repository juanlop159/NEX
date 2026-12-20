"""Check the NEX contour optimizer and optional matched actor / weather movie pairs."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np

from acting_movie import read,sha,stream,picture
from performance import identity,matte
from contour import simplify,profiles,proposal,changed,covered
from backdrop import Backdrop,soften


def cost(values,knots):
    y=np.asarray(values)
    fit=np.interp(np.arange(len(y)),knots,y[list(knots)])
    return float(((y-fit)**2).sum()+16*(len(knots)-1))


def exhaustive(y):
    return min(cost(y,[0,*mid,len(y)-1])
               for n in range(len(y)-1) for mid in combinations(range(1,len(y)-1),n))


def gates(exe):
    pairs=[[[0,10],[200,512]],[[0]*6,[280]*6],
           [[0,2,4,9,21,19,8,0],[110,120,210,210,150,132,128,126]],
           [[50,41,22,36,12,11,11,9,18],[398,392,410,415,420,425,430,420,415]]]
    bad=[[[],[]],[[1],[4]],[[1,2],[3,2]],[[0,-1],[1,2]],[[1,2],[50,513]],
         [[1,1],[2,3,4]],[[1]*66,[2]*66]]
    for pair in pairs:
        knots=simplify(exe,pair)
        assert knots==simplify(exe,pair,'interpret')
        for y,keep in zip(pair,knots,strict=True):
            assert abs(cost(y,keep)-exhaustive(y))<1e-8
    long=[[10+90*(i%2) for i in range(65)],[500]*65]
    a,b=simplify(exe,long)
    assert len(a)<=24 and a[0]==0 and a[-1]==64 and b==[0,64]
    for pair in bad:
        try:
            simplify(exe,pair)
        except subprocess.CalledProcessError:
            continue
        raise AssertionError(pair)
    rig=dict(eyes=[[190,190,15],[285,190,15]],mouth=[241,269,34])
    pic=np.zeros((512,512,3),np.uint8)
    assert proposal(pic,rig,[[155,125],[305,125],[236,390]]) is None
    shape=pic[:,:,0].copy()
    assert profiles(shape) is None
    shape[:,120:390]=1
    pic[:,120:390]=90
    a=soften(pic,shape)
    assert np.isfinite(a).all() and a.min()==0 and a.max()==1
    assert not a[:,:90].any() and (a[:,150:360]==1).all()
    assert np.array_equal(soften(pic,shape),a)
    assert np.array_equal(soften(pic[:,::-1].copy(),shape[:,::-1].copy())[:,150:360],a[:,150:360])
    mask=np.ones((64,64),'f')
    delta=np.zeros_like(mask,bool)
    delta[15,25]=True
    assert covered(mask,rig,delta)
    for row,col in [(15,25),(23,21),(23,35),(33,34)]:
        mask[row,col]=.99
        assert not covered(mask,rig,delta)
        mask[row,col]=1
    return dict(optima=2*len(pairs),refused=len(bad),anchors=4)


def compare(exe,base,night,old,film):
    prev=read(base/'result.json')
    info,_,face,_,spec,_=identity(SimpleNamespace(source=night,nex=exe))
    edge=info['contour']
    assert edge['applied'] and edge['status']=='measured' and not prev.get('contour')
    assert 4<=edge['vertices']==len(spec['outline'])<=48 and spec['band']==16
    assert all(info[k]==prev[k] for k in ('seed','parent','side','rain','place'))
    assets=night/'assets'
    for item in ['actor/subject.f32','actor/subject.png','pose/closed.f32']:
        assert sha(base/'assets'/item)==sha(assets/item)
    delta=changed(assets/'actor',assets/'pose')
    rig=face['rig']
    support=matte(exe,spec)[...,0]
    assert covered(support,rig,delta) and edge['pose_cells']==int(delta.sum())>0
    assert edge['locked']==int((support==1).sum())
    plate=Backdrop(assets,rig,edge)
    for x,y,r,*_ in rig['eyes']+[rig['mouth']]:
        assert plate.alpha[int(y),int(x-r):int(x+r)+1].min()==1
    prior,current=[read(d/'result.json') for d in (old,film)]
    assert prior['source']==sha(base/'result.json') and current['source']==sha(night/'result.json')
    assert all(prior[k]==current[k] for k in ('iris','alignment','plan','parent','side','rain','backend'))
    assert current['iris'] and current['volume'] and current['minimum_step']>=.12
    assert current['audio']['stems']==prior['audio']['stems']
    for stem,signature in prior['audio']['stems'].items():
        assert sha(old/(stem+'.wav'))==sha(film/(stem+'.wav'))==signature
    a,b=[stream(d/'film.mp4','0:a','adts') for d in (old,film)]
    assert a and a==b
    n=current['plan']['frames']
    assert len(current['frames'])==n
    diff=0
    for k,(u,v) in enumerate(zip(prior['frames'],current['frames'],strict=True)):
        assert all(u[key]==v[key] for key in ('signal','controls','tick'))
        assert sha(picture(old,k))==u['sha256'] and sha(picture(film,k))==v['sha256']
        diff+=int(u['sha256']!=v['sha256'])
    assert diff>0
    return dict(verified=n,changed=diff,vertices=edge['vertices'],pose_cells=edge['pose_cells'],
                locked=edge['locked'],iris=current['iris']['status'],aac_bytes=len(a),
                minimum_step=current['minimum_step'],mp4=sha(film/'film.mp4'))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    parser.add_argument('--compare',type=Path,nargs=4,metavar=('BASE','NIGHT','OLD','FILM'))
    args=parser.parse_args()
    exe=args.nex.resolve()
    checks=gates(exe)
    if args.compare:
        checks['matched']=compare(exe,*(p.resolve() for p in args.compare))
    print(json.dumps(checks,separators=(',',':')))
