"""Audit #244 and material-finished movies made from the SAME registered take."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from acting_movie import ROOT,sha as digest
from acting_ambient_movie import measure,regions
from acting_platform_movie import decode,frame,metadata,sha,verify
from fiber import prepare
from panorama import View,full
from wide_export import audio_hash,packets


def tint(im):
    # The two windows were annotated on the original club shot, before -q.
    def window(x):
        r,_,b=im[264:274,x:x+10].mean((0,1))
        return b-r
    return float(window(208)-window(237))


def enamel_check(before,after):
    for box in (np.s_[254:258,214:244],np.s_[279:285,214:244],np.s_[258:274,177:187],
                np.s_[262:264,229:231],np.s_[251:257,244:265]):
        assert np.array_equal(before[box],after[box]),'lip or gum'
    old,new=map(tint,(before,after))
    assert old>52 and .55*old<new<=min(52,.86*old),'split or lost colour'
    teeth=np.s_[263:274,208:247]
    def light(f):
        return (f[teeth].astype(float)/255)**2.2@np.array([.2126,.7152,.0722])
    a,b=map(light,(before,after))
    assert abs(a-b).max()<.002,'light'
    ratio=np.linalg.norm(np.gradient(b))/np.linalg.norm(np.gradient(a))
    assert .94<ratio<1.06,'texture'
    return float(ratio)


def mutants(im,target):
    flat=target.copy()
    box=np.s_[260:277,204:251]
    flat[box]=flat[box].mean(2,keepdims=True)
    softer=target.copy()
    softer[box]=cv2.GaussianBlur(softer[box],(7,7),2.)
    leak=target.copy()
    leak[255,236,0]^=1
    for m in (im,flat,softer,leak):
        try:
            enamel_check(im,m)
        except AssertionError:
            continue
        raise AssertionError('missed bad material')


def support(v,k,u,fiber,old,new):
    shift=v.camera['x']
    a,b=v.eyes
    d=b[0]-a[0]
    y,x=np.nonzero(np.any(old!=new,2))
    assert len(x)<old.shape[0]*old.shape[1]//20
    assert ((x-shift>=0)&(x-shift<512)).all(),'outside'
    i,j=u[y,x-shift].T
    hair=(abs(i-(a[0]+b[0])/2)>1.51*d)|(j<(a[1]+b[1])/2-1.04*d)
    m=~hair
    if m.any():
        assert v.contact is not None and v.contact.amount[k]>.42,'unexposed enamel'
        cx,cy,r,t=v.model.head.rig['mouth']
        assert (abs(i[m]-cx)<1.3*r).all() and (abs(j[m]-cy)<r).all(),'outside mouth'
        diff=np.abs(new[y[m],x[m]].astype(int)-old[y[m],x[m]])
        assert diff.max()<=20,'excessive change'
    if hair.any():
        yy,xx=y[hair],x[hair]
        assert (j[hair]<(a[1]+b[1])/2+1.57*d).all(),'below hair'
        # Reconstruct the post-transmission support independently. Require
        # exposed background or a translucent neighbour within Euclidean 2.
        f=cv2.remap(fiber,u-.5,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        alpha=v.mask(k)
        alpha=alpha*(1-f[:,:,0])
        r=xx-shift
        assert (alpha[yy,r]>.35).all() and (f[yy,r,1]>0).all(),'open gap'
        offsets=[(dy,dx) for dy in range(-2,3) for dx in range(-2,3) if dx*dx+dy*dy<=4]
        exterior=np.minimum.reduce([alpha[np.clip(yy+dy,0,511),np.clip(r+dx,0,511)] for dy,dx in offsets])
        assert (exterior<=.35).all(),'interior'
        step=old[yy,xx].astype(int)-new[yy,xx]
        assert step.min()>0 and step.max()<=5 and not np.ptp(step,axis=1).any(),'halo'
    return [int(hair.sum()),int(m.sum())]


def audit(exe,night,square,base,dest,club):
    (take,s),(a,h),(b,j)=map(metadata,(square,base,dest))
    recipe,update=a['request'],b['request']
    n=take['plan']['frames']
    assert n in (160,280) and recipe['film']==s and recipe['source']==take['source']
    assert recipe['frames']==n and recipe['fps']==20 and recipe['unet']==0
    assert a['camera']==b['camera']==recipe['camera']==update['camera']
    before,after=recipe['programs'],update['programs']
    tag=update['finish']
    assert 'finish' not in recipe and update==dict(recipe,finish=tag,programs=after)
    assert recipe['ambient'] and recipe['cloth'] and recipe['fiber']
    assert tag['version']=='nex-finish/1' and tag['edge_px']==2
    assert ('matiz' in take)==(tag['enamel'] is not None)
    assert after==dict(before,tools=after['tools']) and after['renderer']==take['programs']
    assert set(after['tools'])==set(before['tools'])|{'finish.nex','finish.py'}
    for name,stamp in after['tools'].items():
        if name not in ('plano','panorama.py','finish.nex','finish.py'):
            assert stamp==before['tools'][name]
        assert stamp==digest((ROOT if name in ('plano','entrega') else ROOT/'tools/acting')/name)
    for doc in (a,b):
        assert doc['preview'] is False and doc['unet']==0 and len(doc['frames'])==n
        token=sha(json.dumps(doc['request'],sort_keys=True,separators=(',',':'),allow_nan=False).encode('ascii'))
        for k,row in enumerate(doc['frames']):
            assert row['tick']==k and row['camera']==token and row['input']==take['frames'][k]['sha256']
    control,oldtrack=verify(base,a,n)
    changed,track=verify(dest,b,n)
    assert oldtrack==track==packets(square/'film.mp4',n,(512,512))
    v=View(exe,night,square,[0,0,0])
    fiber,info=prepare(exe,night/'assets/actor/subject.png',v.plate.alpha,v.eyes)
    assert info==update['fiber']
    if club:
        assert tag['enamel'] and n==280 and v.camera['x']==-32
    left,right=hashlib.sha256(),hashlib.sha256()
    eyes=[[],[]]
    teeth,ratios,changes,edge=[],[],[],[]
    with decode(base) as p,decode(dest) as q:
        for k,(x,y) in enumerate(zip(control,changed,strict=True)):
            original,encoded,_=frame(x,a['frames'][k],left,p)
            lit,movie,_=frame(y,b['frames'][k],right,q)
            uv,_,_=v.model.project(v.turns[k],v.motion[k])
            assert sha(uv.tobytes())==v.maps[str(k)]
            changes.append(support(v,k,full(uv),fiber,original,lit))
            for box in list(regions(uv,v.eyes,v.model.head.rig,v.camera['x']))[:2]:
                assert np.array_equal(original[box],lit[box]),('eyes',k)
                for rows,old,new in ((eyes[0],original,lit),(eyes[1],encoded,movie)):
                    rows.append(measure(old[box],new[box]))
                    if k==0:
                        assert measure(old[box],np.roll(old[box],1,axis=1))[0]==1
            if club and k>=225:
                band=np.s_[122:245,405:444]
                delta=original[band].astype(int)-lit[band]
                edge.append(int((delta[:,:,0]>=3).sum()))
                assert edge[-1]>0,('unchanged curls',k)
                if k>=260:
                    ratios.append(enamel_check(original,lit))
                    teeth.append(list(map(tint,(original,lit,encoded,movie))))
                    assert .5*teeth[-1][2]<teeth[-1][3]<=52,('decoded smile',k,teeth[-1])
                if k==279:
                    mutants(original,lit)
    assert left.hexdigest()==a['export']['rgb'] and right.hexdigest()==b['export']['rgb']
    assert [metadata(path)[1] for path in (base,dest)]==[h,j]
    def scores(values):
        peak,score,ratio=np.asarray(values).T
        return dict(n=len(score),peak=int(peak.max()),min=float(score.min()),rms=[ratio.min(),ratio.max()])
    out=dict(frames=n,control=h,finished=j,mp4=b['export']['mp4'],audio=audio_hash(track),
             packets=len(track[1]),samples=2400*n,png=scores(eyes[0]),h264=scores(eyes[1]),
             changed=np.sum(changes,axis=0).tolist(),active=np.count_nonzero(changes,axis=0).tolist())
    if club:
        out.update(teeth=teeth,texture=[min(ratios),max(ratios)],curl=[min(edge),max(edge)],rejected=4)
    print(json.dumps(out,allow_nan=False,sort_keys=True))
    for name in ('png','h264'):
        assert out[name]['peak']==0 and out[name]['min']>.90,(name,out[name])
    if club:
        assert min(out['changed'])>0 and len(ratios)==20 and len(edge)==55


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('nex','night','square','base','dest'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--club',action='store_true',help='also verify the annotated Luz performance')
    a=parser.parse_args()
    audit(a.nex.resolve(),a.night,a.square,a.base,a.dest,a.club)
