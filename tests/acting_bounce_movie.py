"""Matched NEX wide movies. Validate spatial support, time and sound independently."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from acting_movie import ROOT
from acting_ambient_movie import regions,measure
from acting_platform_movie import decode,frame,metadata,verify
from acting_turn_eyes import aperture
from panorama import View,Lens,full,digest
from ambient import Ambient
from bounce import Bounce
from wide_export import audio_hash
from checkpoints import key


def pair(view,a,b,sets,beacon):
    ref,new=a['request'],b['request']
    assert 'bounce' not in ref and ref['film']==view.movie and ref['source']==view.source
    start,end=ref['programs'],new['programs']
    if 'platform' in ref:
        from platform_light import prepare
        view.platform,platform=prepare(view.exe,view,None,None)
        assert platform==ref['platform']
    if 'stage' in ref:
        from stage_light import prepare
        view.stage,stage=prepare(view.exe,view)
        assert stage==ref['stage']
    assert bool(sets)==('journey' in ref) and bool(beacon)==('beacon' in ref)
    if sets:
        from journey import Journey
        view.journey=Journey(view,sets,beacon)
        assert view.journey.info==ref['journey']
        if beacon:
            assert view.journey.beacon.info==ref['beacon']
    view.ambient=Ambient(Lens(view))
    assert view.ambient.info==ref['ambient']
    clock=Bounce(view)
    assert new==dict(ref,bounce=clock.info,programs=end)
    assert end==dict(start,tools=end['tools'])
    for name,stamp in start['tools'].items():
        if name not in ('ambient.py','plano','panorama.py'):
            assert end['tools'][name]==stamp,name
    assert set(end['tools'])==set(start['tools'])|{'bounce.nex','bounce.py'}
    for name,stamp in end['tools'].items():
        assert digest((ROOT if name in ('plano','entrega') else ROOT/'tools/acting')/name)==stamp
    for doc in (a,b):
        assert doc['version']=='nex-panorama/1' and doc['preview'] is False
        assert doc['camera']==doc['request']['camera']==view.camera
        assert doc['unet']==0 and len(doc['frames'])==view.n
        token=key(doc['request'])
        for i,row in enumerate(doc['frames']):
            assert row['camera']==token and row['tick']==i and row['input']==view.records[i]['sha256']
    return clock


def isolate(left,right,uv,shift,eyes,row):
    yy,xx=np.nonzero(np.any(left!=right,axis=2))
    assert not len(xx) or row[8]<.86,'closed eye'
    assert np.all((0<=xx-shift)&(xx-shift<512)),'outside head'
    u,v=uv[yy,xx-shift].T
    a,b=[aperture(u,v,eye,row) for eye in eyes]
    assert (a^b).all(),'outside lids'
    assert not np.any((left[yy,xx]<255)&(right[yy,xx]==255)),'new clipping'
    return len(xx)


def location(uv,box,origin,pose,pupil,shift):
    # Independent ellipse in material coordinates. Track iris texture
    # separately from the larger eye aperture used for still selection.
    x,y,w,h,roll=box
    u,v=uv.transpose(2,0,1)
    yy,xx=np.nonzero((abs(u-x)<2*w)&(abs(v-y)<2*h))
    a,b=u[yy,xx],v[yy,xx]
    c,s=np.cos(roll),np.sin(roll)
    region=(((a-x)*c+(b-y)*s)/(1.15*w))**2+(((b-y)*c-(a-x)*s)/(1.2*h))**2<=1
    theta=np.deg2rad(pose[:2])
    d,e=1.14*w*np.sin(theta)
    ix,iy,r=origin
    rho=np.hypot((a-ix-c*d+s*e)/(r*np.cos(theta[0])),(b-iy-s*d-c*e)/(r*np.cos(theta[1])))
    iris=aperture(a,b,box,pose)&(rho>pupil+.08)&(rho<.94)
    xx+=shift
    return (yy[region],xx[region]),(yy[iris],xx[iris])


def detail(image,area,iris):
    def grad(coords):
        y,x=coords
        return np.hypot(image[y+1,x]-image[y-1,x],image[y,x+1]-image[y,x-1])*.5
    y,x=iris
    tone=image[y,x]
    non_glint=(tone<135)&(tone>5)
    return [float(np.ptp(np.percentile(image[area],[5,95]))),float(np.percentile(grad(area),80)),
            float(np.median(grad(iris)[non_glint])) if non_glint.sum()>=12 else None]


def steady(trace):
    a=np.asarray(trace)
    assert np.max(abs(np.diff(a)))<1.,'pulsing fill'


def response(samples,cuts,codec):
    # Compare variant minus control, never raw exposure of the moving set.
    # Ignore transitions across edits or through closing eyelids.
    opened=np.array([s['closed']<=.04 for s in samples])
    gains=np.array([s['gain'] for s in samples])
    delta=np.array([[e[codec]['delta'] for e in s['eyes']] for s in samples])
    valid=opened[1:]&opened[:-1]&~np.isin(np.arange(1,len(samples)),cuts)
    step=np.abs(np.diff(delta,axis=0))[valid]
    strong=delta[opened[:,None]&(gains>=.25)]
    assert step.size and strong.size and np.isfinite(delta).all(),'missing eye response'
    assert np.median(strong)>0,'lost bounce in shadow'
    if codec=='png':
        assert step.max()<1.,'pulsing open eyes'
    return dict(strong=int(strong.size),lift=float(np.median(strong)),step=float(step.max()))


def validate(metrics):
    peak,corr,ratio=np.array(metrics).T
    assert peak.max()==0 and corr.min()>.90,(peak.max(),corr.min(),int(corr.argmin())//2)
    return dict(windows=len(corr),peak=int(peak.max()),minimum=float(corr.min()),
                ratio=[float(ratio.min()),float(ratio.max())])


def reject(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise AssertionError('mutation went undetected')


def run(exe,night,take,before,after,station,trace,sets,beacon):
    view=View(exe.resolve(),night,take,[0,0,0])
    (a,ah),(b,bh)=map(metadata,(before,after))
    clock=pair(view,a,b,sets,beacon)
    old,sound=verify(before,a,view.n)
    new,track=verify(after,b,view.n)
    assert sound==track
    h,g=hashlib.sha256(),hashlib.sha256()
    metrics=[[],[]]
    selected=set(view.doc['plan']['beats'])
    if station:
        selected.update(range(23,31))
    samples=[]
    safety=0
    with decode(before) as first,decode(after) as second:
        for k in range(view.n):
            p,q,_=frame(old[k],a['frames'][k],h,first)
            r,t,_=frame(new[k],b['frames'][k],g,second)
            view.mask(k)
            uv=view.model.project(view.turns[k],view.motion[k])[0]
            lookup=full(uv)
            shift=view.camera['x']
            pose=view.poses[k]
            args=(lookup,shift,view.eyes,pose)
            count=isolate(p,r,*args)
            if k==0:
                altered=p.copy()
                altered[0,0,0]^=1
                reject(isolate,p,altered,*args)
                safety+=1
            if pose[8]>=.86 and safety==3:
                altered=p.copy()
                altered[0,0,0]^=1
                reject(isolate,p,altered,*args)
                safety+=1
            boxes=list(regions(uv,view.eyes,view.model.head.rig,shift))[:2]
            row=dict(k=k,pixels=count,closed=float(pose[8]),yaw=float(view.turns[k]),
                     gain=clock.rays[k,:,4:].mean(1).tolist(),eyes=[])
            for i,(box,eye,origin) in enumerate(zip(boxes,view.eyes,view.doc['iris']['centres'],strict=True)):
                area,iris=location(lookup,eye,origin,pose,view.signals[k,3],shift)
                local=(area[0]-box[0].start,area[1]-box[1].start)
                # Only crop after projecting. The same coordinates are used
                # on all four decoded images, including the compressed pair.
                item={}
                for codec,collection,x,y in [('png',metrics[0],p,r),('h264',metrics[1],q,t)]:
                    collection.append(measure(x[box],y[box]))
                    if k==0 and i==0:
                        reject(validate,[measure(x[box],np.roll(x[box],1,axis=1))])
                        safety+=1
                    def gray(z):
                        return cv2.cvtColor(z[box],cv2.COLOR_RGB2GRAY).astype('f')
                    left,right=gray(x),gray(y)
                    item[codec]=dict(delta=float((right[local]-left[local]).mean()))
                    if k in selected:
                        item[codec].update(before=detail(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype('f'),area,iris),
                                           after=detail(cv2.cvtColor(y,cv2.COLOR_RGB2GRAY).astype('f'),area,iris))
                row['eyes'].append(item)
            samples.append(row)
    assert h.hexdigest()==a['export']['rgb'] and g.hexdigest()==b['export']['rgb']
    assert [metadata(path)[1] for path in (before,after)]==[ah,bh]
    active=sum(row['pixels']>0 for row in samples)
    closed=sum(row['closed']>=.86 for row in samples)
    assert active and closed
    if trace:
        with trace.open('x') as f:
            print(json.dumps(samples,allow_nan=False),file=f)
    report=dict(frames=view.n,active=active,closed=closed,packets=len(sound[1]),audio=audio_hash(sound),
                source=ah,target=bh,mp4=b['export']['mp4'],peak_pixels=max(row['pixels'] for row in samples),
                png=validate(metrics[0]),h264=validate(metrics[1]))
    cuts=b['request'].get('journey',{}).get('cuts',[])
    for codec in ('png','h264'):
        report[codec]['response']=response(samples,cuts,codec)
    dark=[dict(row,eyes=[{'png':{'delta':0}}]*2) for row in samples]
    reject(response,dark,cuts,'png')
    safety+=1
    if station:
        assert view.doc['plan']['beats']==[23,76,130]
        for codec in ('png','h264'):
            held=[row['eyes'][1][codec] for row in samples[23:31]]
            values=np.asarray([[m['before'],m['after']] for m in held],float)
            assert np.isfinite(values).all()
            assert (values[:,1,1].mean()>values[:,0,1].mean()),codec
            delta=[row['delta'] for row in held]
            if codec=='png':
                steady(delta)
                reject(steady,np.mean(delta)+np.tile([-1.,1.],4))
                safety+=1
            report[codec]['hold']=dict(average=values.mean(0).tolist(),
                        largest_step=float(np.max(abs(np.diff(delta)))),
                        first=values[0].tolist())
    report['mutations']=safety
    print(json.dumps(report,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('nex','night','take','before','after'):
        p.add_argument(name,type=Path)
    p.add_argument('--station',action='store_true',help='check the annotated Ines hold')
    p.add_argument('--trace',type=Path)
    p.add_argument('--sets',nargs='+',type=Path)
    p.add_argument('--beacon',nargs=6,type=int)
    a=p.parse_args()
    if not __debug__:
        p.error('enable assertions')
    run(a.nex,a.night,a.take,a.before,a.after,a.station,a.trace,a.sets,a.beacon)
