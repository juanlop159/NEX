"""Matched cascade experiment on verified, decoded pairs. The Inés windows are fixture-specific."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from acting_movie import sha
from acting_ambient_movie import gradient,measure,regions
from acting_platform_movie import decode,frame,metadata,verify
from panorama import View
from wide_export import audio_hash


def offset(a,b,box,limit=8):
    x,y,r,s=box
    roi=gradient(a)[y:s,x:r]
    area=gradient(b)[y-6:s+6,x-limit:r+limit]
    scores=cv2.matchTemplate(area,roi,cv2.TM_CCORR_NORMED)
    j,i=np.unravel_index(scores.argmax(),scores.shape)
    return [int(i-limit),int(j)-6,float(scores[j,i])]


def ridge(a,b,box):
    x,y,r,s=box
    ga=gradient(a[y-2:s+2,x-8:r+8])[2:-2,8:-8]
    gb=gradient(b[y-2:s+2,x-8:r+8])[2:-2,2:-2]
    values=cv2.matchTemplate(gb,ga,cv2.TM_CCORR_NORMED)[0]
    i=int(values.argmax())
    assert 0<i<len(values)-1
    l,c,r=map(float,values[i-1:i+2])
    return i-6+.5*(r-l)/max(2*c-l-r,1e-9)


def gap(im):
    line=im[306,430:480].astype('f')
    edge=np.diff(np.r_[0,(line[:,2]-line[:,0])>25,0])
    runs=[int(b-a) for a,b in zip(np.where(edge==1)[0],np.where(edge==-1)[0])
          if a<=23 and b>=25 and b<50]
    patch=gradient(im)[273:323,435:479]
    return max(runs,default=0),float(np.sqrt(np.mean(np.sum(patch**2,axis=-1))))


def lag(signals):
    a,b=np.array(signals).T
    return int(np.correlate(b-b.mean(),a-a.mean(),'full').argmax()+1-len(a))


def inspect_ines(samples,tracks):
    upper=(404,251,474,342)
    tip=(405,404,478,427)
    lower=(405,398,493,453)
    info={}
    for i,label in enumerate(('png','h264')):
        original,changed=samples[28][i]
        original2,changed2=samples[76][i]
        def pair(box,limit=8):
            return [offset(original,original2,box,limit),offset(changed,changed2,box,limit)]
        visual=tracks[i]
        differences=np.diff(np.round(visual),axis=0)
        info[label]=dict(upper=pair(upper),lower=pair(lower),tip=pair(tip),
                         mouth=pair((229,290,270,318),72),
                         motion_lag=lag(visual),peak_step=np.max(abs(differences),axis=0).tolist(),
                         gap=[[gap(p) for p in samples[k][i]] for k in (28,76)])
    return info


def report(args):
    u,uh=metadata(args.old)
    w,wh=metadata(args.new)
    a,ah=metadata(args.control)
    z,zh=metadata(args.variant)
    n=w['plan']['frames']
    assert u['plan']==w['plan'] and n in (160,280)
    assert all(u.get(k)==w.get(k) for k in ('source','stages','timing','alignment','cue',
               'rain','side','gesture','iris','reflections','eyelid','matiz'))
    assert 'cascade' not in u['volume']
    assert w['volume']['cascade']['version']=='nex-cascade/1'
    assert u['audio']['stems']==w['audio']['stems'] and len(u['audio']['stems'])==4
    for name,h in w['audio']['stems'].items():
        assert sha(args.old/(name+'.wav'))==sha(args.new/(name+'.wav'))==h
    assert dict(a['camera'],contrast=z['camera']['contrast'])==z['camera']
    assert a['request']['film']==uh and z['request']['film']==wh
    old,t=verify(args.control,a,n)
    new,t2=verify(args.variant,z,n)
    assert t==t2
    v=View(args.nex.resolve(),args.night,args.new,[0,0,0])
    digest1,digest2=hashlib.sha256(),hashlib.sha256()
    still,video=[],[]
    samples={}
    tracks=[[],[]]
    sizes=[]
    bounds=[896,504,-1,-1]
    with decode(args.control) as first,decode(args.variant) as second:
        for k in range(n):
            p,q,_=frame(old[k],a['frames'][k],digest1,first)
            r,s,_=frame(new[k],z['frames'][k],digest2,second)
            for f in ('signal','controls'):
                assert u['frames'][k][f]==w['frames'][k][f]
            v.mask(k)
            uv=v.model.project(v.turns[k],v.motion[k])[0]
            for box in list(regions(uv,v.eyes,v.model.head.rig,z['camera']['x']))[:3]:
                assert np.array_equal(p[box],r[box]),('eyes or mouth',k)
                still.append(measure(p[box],r[box]))
                video.append(measure(q[box],s[box]))
            change=np.any(p!=r,axis=2)
            y,x=np.nonzero(change)
            sizes.append(len(y))
            if len(y):
                bounds=[int(f(b,d)) for b,d,f in zip(bounds,[x.min(),y.min(),x.max(),y.max()],[min,min,max,max])]
            if args.ines:
                for box in (np.s_[370:435,165:287],np.s_[410:,203:267],np.s_[166:321,135:315],
                            np.s_[:,520:],np.s_[460:,:]):
                    assert not change[box].any(),('neck, face, coat or set',k,box)
                if k in (28,76):
                    samples[k]=[(p,r),(q,s)]
                for j,(left,right) in enumerate(((p,r),(q,s))):
                    tracks[j].append([ridge(left,right,b) for b in ((404,251,474,342),(405,404,478,427))])
            if args.short:
                assert not change.any() and u['frames'][k]==w['frames'][k],k
    assert digest1.hexdigest()==a['export']['rgb'] and digest2.hexdigest()==z['export']['rgb']
    if args.short:
        assert w['volume']['cascade']['cells']==[0,0] and a['export']['mp4']==z['export']['mp4']
    def stats(rows):
        return dict(n=len(rows),peak=max(r[0] for r in rows),correlation=min(r[1] for r in rows))
    data=dict(frames=n,original=a['export']['mp4'],variant=z['export']['mp4'],png=stats(still),h264=stats(video),
              packets=len(t[1]),audio=audio_hash(t),samples=n*2400,active=sum(x>0 for x in sizes),
              max_pixels=max(sizes),changed_box=bounds if any(sizes) else None,
              cascade=w['volume']['cascade'],min_step=w['minimum_step'])
    if args.ines:
        data['guide_lag']=lag(np.array(w['volume']['motion'])[:,-2:])
        data['detail']=inspect_ines(samples,tracks)
    print(json.dumps(data,allow_nan=False),flush=True)
    assert data['min_step']>.12 and data['h264']['peak']==data['png']['peak']==0
    if args.moving or args.ines:
        assert data['active']>0 and all(data['cascade']['cells'])
    if args.ines:
        assert 1<=data['guide_lag']<=2
        for label,row in data['detail'].items():
            assert row['upper'][0][0]==0 and 3<=-row['upper'][1][0]<=6,label
            assert row['tip'][0][0]==0 and 1<=-row['tip'][1][0]<=3,label
            assert row['mouth'][0][:2]==row['mouth'][1][:2],label
            if label=='png':
                for before,after in row['gap']:
                    assert after[0]>=10 and after[1]>=.9*before[1],(before,after)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('nex','night','old','new','control','variant'):
        p.add_argument(arg,type=Path)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--ines',action='store_true')
    group.add_argument('--moving',action='store_true')
    group.add_argument('--short',action='store_true')
    if not __debug__:
        p.error('enable assertions')
    report(p.parse_args())
