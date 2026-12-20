"""Compare wet-eye photometry to the control, with independent sphere intersections."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np

from cap import coordinates, SCALE
from lumen_cornea import Geometry,Image,control,digest,m,full,chief,project,DEPTH,INDEX,lamps,reject
from tear import opening,transmit,window_shadow


def shadow_fixture():
    # A vertical occluder lies between the centre and the fixed
    # window. Moving only the warm key must not alter that shadow.
    z=np.zeros((64,96),'f')
    z[:,52:60]=.65
    raster=SimpleNamespace(z=z,ids=np.ones_like(z),ends=[1,2])
    body=SimpleNamespace(raster=raster,mesh=SimpleNamespace(scale=60.))
    row=np.zeros(55)
    row[21]=1
    shadow=window_shadow(body,row)
    assert shadow.shape==(128,192)
    assert shadow[64,80]>.97 and shadow[64,144]<.01
    row[16:18]=[-1.,.4]
    np.testing.assert_array_equal(window_shadow(body,row),shadow)
    row[24]=180
    opposite=window_shadow(body,row)
    assert opposite[64,80]<.01 and opposite[64,144]>.97
    raster.ids[:,52:60]=0
    assert not window_shadow(body,row).any()


def fixture(exe,tmp):
    shadow_fixture()
    rng=np.random.default_rng(205)
    for mode in ('run','interpret'):
        for h,w,r in [(1,1,1),(11,35,2),(45,67,4),(8,27,7)]:
            z=rng.uniform(0,1,(h,w)).astype('f')
            spot=np.full_like(z,.02)
            spot[h//2,w//2]=.8
            result=opening(exe,tmp,[(z,r),(spot,r)],mode)
            for before,after in zip((z,spot),result):
                # Use a dense 2-D morphology kernel, not the sliding queue.
                mat=cv2.morphologyEx(before,cv2.MORPH_OPEN,np.ones((2*r+1,2*r+1),'uint8'),
                                     borderType=cv2.BORDER_REPLICATE).astype(float)
                available=before.astype(float)-mat-(.008+.15*mat)
                t=np.clip(available/(.046+.25*mat),0,1)
                predicted=before.astype(float)-np.maximum(0,available)*t*t*(3-2*t)
                np.testing.assert_allclose(before*after,predicted,rtol=0,atol=8e-8)
            if w>1:
                assert result[1][h//2,w//2]<.05
                assert np.all(result[1][spot<.1]==1)
        reject(opening,exe,tmp,[(z,0),(z,r)],mode)
        reject(opening,exe,tmp,[(z-2,r),(z,r)],mode)
    # A fixed view sees the same front reflection until the lid eclipses
    # the lamp. With no lamp, the dark base cannot gain a new highlight.
    q=np.zeros(3)
    y=np.array([0,-.98,-1.2])
    one=np.ones(3)
    old=np.full((3,3),.04)
    film=(one,np.array([0,0,1.]),old,one)
    hit=np.tile([0,0,0,-.6,.8,.8],(3,1))
    args=(old,hit,one,q,y,(30,30,15,6,0),-one,one,one,10)
    lit=transmit(film,old,old,*args)
    assert (lit[0]>old[0]).all() and np.array_equal(lit[1:],old[1:])
    assert np.array_equal(transmit(film,old,0*old,*args),old)
    print('PASS flat field, solitary glare, two engines, broad shadows and lid occlusion')


def classify(uv,eye,radius,ctrl,lights):
    pts,q,b,xy=coordinates(uv,eye,radius,ctrl,wet=True)
    # Same quadrature as the renderer. Solve the ray intersections with
    # the independent quadratic oracle and use angular lamp distances.
    data=project(xy.astype('f'),ctrl,DEPTH,INDEX)
    ray=data[:,2:5]*(2*data[:,5:6])-ctrl[3:6]
    direct=np.zeros(len(xy),bool)
    t=eye[4]
    rotation=np.array([[np.cos(t),np.sin(t),0],[-np.sin(t),np.cos(t),0],[0,0,1]])
    for lamp in lights:
        axis=rotation@lamp[:3]
        gap=np.arccos(np.clip(ray@axis,-1,1))
        direct|=(gap<2*np.arcsin((2.35*lamp[4]+.025)/2))&(data[:,2:5]@axis>0)
    direct&=data[:,5]>0
    rho=np.linalg.norm(data[:,:2],axis=1)*SCALE/(1-DEPTH*(1-1/INDEX))
    inside=(rho<.8)&(data[:,5]>0)&(abs(b)<.6*(1-q*q))
    return pts,inside.reshape(4,-1).all(0),direct.reshape(4,-1).any(0)


def compare(exe,ctrl,cache,before,after,tmp):
    docs=[m.manifest(p/'result.json') for p in (before,after)]
    old,new=[d['identity'] for d in docs]
    a,b=[d['continuity'] for d in (old,new)]
    assert old==dict(new,continuity=a) and a['cornea'] and b['cornea']
    assert not a.get('wet') and b['wet'] and b['nex']==digest(exe)
    assert docs[1]['lens']==dict(docs[0]['lens'],film='nex-tear/2')
    assert all(a[k]==b[k] for k in ('input','parent','control','frames'))
    assert a['control']==digest(ctrl/'result.json')
    base,specs,rows,_=control(exe,ctrl)
    assert len(rows)==len(docs[0]['frames'])==len(docs[1]['frames'])==280
    chart=Geometry(exe,cache,base['identity'],specs,0,old['lumen']['subject'])
    kept=0
    summary={}
    try:
        controls=chief(exe,tmp,chart.rig,rows)
        light=lamps(exe,tmp,rows)
        for k,row in enumerate(rows):
            paths=[folder/f'frame_{k:03d}.png' for folder in (before,after)]
            hashes=[digest(p) for p in paths]
            assert [d['frames'][k]['sha256'] for d in docs]==hashes
            if row[0]!=0 or row[11]>.04:
                assert hashes[0]==hashes[1]
                kept+=1
                continue
            images=[]
            for path in paths:
                with Image.open(path) as im:
                    assert im.mode=='RGB' and im.size==(704,396)
                    images.append(np.asarray(im.convert('L')))
            uv=full(chart.sample(row)[...,:2])
            for j,(eye,radius) in enumerate(zip(chart.rig['eyes'],docs[0]['lens']['radii'])):
                pts,core,cone=classify(uv,eye,radius,controls[k,j],light[k])
                key=('turn' if abs(row[1])>=15 else 'front')+'LR'[j]
                values=np.stack([im[pts] for im in images],axis=-1).astype('f')
                group=summary.setdefault(key,dict(count=0,unlit_pixels=0,unlit_energy=[0,0],
                                                lit_pixels=0,lit_energy=[0,0],no_lamp=[]))
                group['count']+=1
                if not cone.any():
                    group['no_lamp'].append(k)
                # Same fixed 90/255 threshold as the previous visual review.
                # These are display code values, not radiometric quantities.
                for label,pixels in [('unlit',core&~cone),('lit',cone)]:
                    group[label+'_pixels']+=int(pixels.sum())
                    energy=np.maximum(values[pixels]-90,0).sum(0).astype(int)
                    group[label+'_energy']=(energy+group[label+'_energy']).tolist()
    finally:
        chart.close()
    assert kept==148 and sum(x['count'] for x in summary.values())==264
    return dict(source=[digest(p/'result.json') for p in (before,after)],kept=kept,groups=summary)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--job',nargs=4,type=Path,metavar=('CONTROL','CACHE','EMITTER','WET'))
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        if a.job:
            print(json.dumps(compare(a.nex.resolve(),*a.job,Path(folder)),separators=(',',':')))
        else:
            fixture(a.nex.resolve(),Path(folder))
