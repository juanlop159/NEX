"""Audit a --fibra control and its --reloj variant, including the decoded second hand."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np

from acting_movie import ROOT,read,sha
from acting_wide_border import SIZE,stamp
from acting_wide_export import audit as export_audit
from acting_wide_identity import pixels,projected
from performance import compile_take,fingerprint,identity,matte,rigged_head
from backdrop import Backdrop
from registration import register
from transport import Volume,response
from nocturne import full
from wide_export import FFMPEG,movie

# At half radius for a 100 px dial, 2 and 3 degrees allow 1.75 and
# 2.62 px respectively. Allow extra chroma spread in 4:2:0 video.
LIMITS={'png':2.,'h264':3.}


class Hand:
    """Measure a red ray from the dial centre, without a predicted direction."""
    def __init__(self,screen):
        cx,cy,r=screen
        y,x=np.ogrid[:SIZE[1],:SIZE[0]]
        dx,dy=x+.5-cx,y+.5-cy
        distance=np.hypot(dx,dy)/r
        # Exclude the hub, counterweight, hour marks and bezel.
        self.indices=np.nonzero((distance>=.30)&(distance<=.70))
        self.outer=distance[self.indices]>=.5
        self.rays=(dx+1j*dy)[self.indices]/r
        self.radius=r

    def angle(self,image,kind,k):
        red,green,blue=image[self.indices].astype(float).T
        # Suppress brass (green > blue), magenta and neutral bevels.
        weight=np.maximum(red-green-.7*abs(green-blue)-45,0)
        # Require a stroke through both bands, not a glint or marker.
        for band in (self.outer,~self.outer):
            assert weight[band].sum()>=self.radius*4,('missing red hand',kind,k)
        vector=(self.rays*weight).sum()
        assert abs(vector)>=.95*(abs(self.rays)*weight).sum(),('scattered red',kind,k)
        return float(np.degrees(np.arctan2(vector.real,-vector.imag))%360)


def trajectory(angles,start,kind):
    # Check every instant, including the wrap at 12 o'clock. Also check
    # speed over the whole take so the angular tolerance cannot hide drift.
    ticks=np.arange(len(angles))
    expected=((start+ticks/20)%60)*6
    errors=np.abs((np.asarray(angles)-expected+180)%360-180)
    peak=int(errors.argmax())
    assert errors[peak]<=LIMITS[kind],('wrong angle',kind,peak,angles[peak],expected[peak])
    speed=float(np.polyfit(ticks,np.unwrap(angles,period=360),1)[0])
    assert abs(speed-.3)<=.015,('wrong speed',kind,speed)
    return dict(max_deg=float(errors[peak]),frame=peak,mean_deg=float(errors.mean()),
                deg_per_frame=speed,limit_deg=LIMITS[kind])


def video_angles(path,hand,n):
    cmd=[*FFMPEG,*movie(path),'-map','0:v:0','-fps_mode','passthrough',
         '-pix_fmt','rgb24','-threads','1','-f','rawvideo','-']
    angles=[]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        try:
            for k in range(n):
                data=proc.stdout.read(SIZE[1]*SIZE[0]*3)
                assert len(data)==SIZE[1]*SIZE[0]*3,('short video',k)
                image=np.frombuffer(data,np.uint8).reshape(SIZE[1],SIZE[0],3)
                angles.append(hand.angle(image,'h264',k))
            assert not proc.stdout.read(1) and proc.wait(timeout=30)==0,'incomplete video'
        finally:
            if proc.poll() is None:
                proc.kill()
    return angles


def difference(old,new,screen,k):
    yy,xx=np.nonzero(np.any(old!=new,axis=2))
    x,y,r=screen
    assert len(yy)>0,('unchanged frame',k)
    assert ((xx+.5-x)**2+(yy+.5-y)**2<=(1.78*r+1)**2).all(),('outside dial',k)
    return len(yy)


def protected(original,old,new,shift,k,lookup,alpha,eyes,mouth):
    lo,hi=max(-shift,0),min(512,SIZE[0]-shift)
    view=np.s_[:SIZE[1],lo:hi]
    screen=np.s_[:,lo+shift:hi+shift]
    changed=np.any(old[screen]!=new[screen],axis=2)
    opacity=cv2.remap(alpha,lookup[view]-.5,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    opaque=opacity==1
    counts=[]
    for j,zone in enumerate(projected(lookup,eyes,mouth)):
        visible=zone[view]
        area=int(visible.sum())
        assert area>0 and area==zone.sum() and opaque[visible].all(),('exposed feature',k,j)
        assert not changed[visible].any() and np.array_equal(
            original[view][visible],new[screen][visible]),('changed feature',k,j)
        counts.append(area)
    # Include hairline, temples and ears in the moving face mask.
    a,b=eyes
    distance=b[0]-a[0]
    assert distance>0
    u,v=lookup[view].astype(float).transpose(2,0,1)
    u=(u-(a[0]+b[0])*.5)/distance
    v=(v-(a[1]+b[1])*.5)/distance
    face=(abs(u)<=1.51)&(v>=-1.04)&(v<1.57)&(opacity>0)
    assert not changed[face].any(),('changed face',k)
    assert not changed[opaque].any(),('changed opaque actor',k)
    return counts+[int(face.sum()),int(opaque.sum())]


def manifests(exe,night,take,base,clock,src,control,variant):
    recipe=control['request']
    tag=variant['request']['clock']
    assert recipe['version']=='nex-wide-plan/1' and recipe['borde'] is False
    assert recipe['clock'] is None and variant['request']==dict(recipe,clock=tag)
    assert recipe['fiber']['version']=='nex-fiber/1'
    assert 0<=recipe['fiber']['pixels']<=512*512//14
    assert len(bytes.fromhex(recipe['fiber']['sha256']))==32
    assert tag['version']=='nex-dial/1' and type(tag['amber']) is bool
    assert type(tag['start']) is int and 0<=tag['start']<86400
    camera=recipe['camera']
    assert type(camera['x']) is int and -64<=camera['x']<=448
    for key in ('plate','screen'):
        x,y,r=tag[key]
        assert all(type(t) in (float,int) and np.isfinite(t) for t in (x,y,r))
        w,h=(512,512) if key=='plate' else SIZE
        assert r>0 and 0<=x<w and 0<=y<h
    expected=np.array(tag['plate'])*(camera['span']/512)+[camera['left'],-camera['top'],0]
    assert np.allclose(expected,tag['screen'],rtol=0,atol=.001),('wrong dial projection',expected)
    assert recipe['source']==src['source']==sha(night/'result.json')
    assert recipe['film']==sha(take/'result.json') and recipe['unet']==0
    assert recipe['fps']==20 and tuple(recipe['size'])==SIZE
    assert recipe['programs']['renderer']==src['programs']==fingerprint(exe)
    tools=recipe['programs']['tools']
    assert {'plano','entrega','panorama.nex','panorama.py','wide_export.py',
            'fiber.nex','fiber.py','dial.nex','dial.py'}<=tools.keys()
    assert recipe['programs']['dial_font']==sha(ROOT/'art/sketch/font.nex')
    for name,digest in tools.items():
        assert Path(name).name==name
        assert sha((ROOT if name in ('plano','entrega') else ROOT/'tools/acting')/name)==digest
    n=recipe['frames']
    assert n in (160,280) and n==src['plan']['frames']==len(src['frames'])
    assert src['version']=='nex-directed/1' and src['preview'] is False
    assert src['eyelid'] and src['reflections'] and src['volume'] and src['iris']
    original=take/'film.mp4'
    assert sha(original)==src['exports']['film.mp4']
    for doc,folder in ((control,base),(variant,clock)):
        assert doc['version']=='nex-panorama/1' and doc['unet']==0 and doc['preview'] is False
        assert doc['camera']==camera and len(doc['frames'])==n
        reused=doc['reused']
        assert len(set(reused))==len(reused) and all(type(k) is int and 0<=k<n for k in reused)
        assert doc['export']==export_audit(folder,original,n)
    return tag


def audit(exe,night,take,base,clock):
    src,control,variant=[read(folder/'result.json') for folder in (take,base,clock)]
    tag=manifests(exe,night,take,base,clock,src,control,variant)
    meta,stages,face,alignment,scene,target=identity(SimpleNamespace(nex=exe,source=night))
    assert meta['contour']['applied'] and src['stages']==stages and src['alignment']==alignment
    assert all(src[key]==meta[key] for key in ('parent','rain','side'))
    actor=night/'assets/actor/subject.png'
    _,_,iris=register(exe,actor,target[2],face['style'],alignment)
    assert src['iris']==iris and len(iris['apertures'])==2
    plan,timing,controls,signals,cue=compile_take(exe,src['plan']['line'],meta['side'],meta['seed'],meta['rain'])
    assert plan==src['plan'] and timing==src['timing'] and cue==read(take/'cue.json')
    head,protect=rigged_head(target[2],matte(exe,scene))
    model=Volume(head,protect,actor)
    lag=response(exe,signals[:,4])[:-1]
    maps=src['volume']['maps']
    assert dict(model.audit(signals[:-1,4],lag),maps=maps)==src['volume']
    alpha=Backdrop(night/'assets',face['rig'],meta['contour']).alpha
    shift=control['camera']['x']
    first,second=stamp(control['request']),stamp(variant['request'])
    hand=Hand(tag['screen'])
    counts=[]
    angles=[]
    support=np.zeros(5,dtype=np.int64)
    for k,(a,b,f) in enumerate(zip(control['frames'],variant['frames'],src['frames'],strict=True)):
        assert all(type(row['tick']) is int and row['tick']==k for row in (a,b,f))
        assert f['signal']==signals[k].tolist() and f['controls']==controls[k].tolist()
        assert a['input']==b['input']==f['sha256']
        assert a['camera']==first and b['camera']==second
        assert a['visibility']['before']==b['visibility']['before']
        for record in (a,b):
            for side in ('before','after'):
                for metric in ('area','contrast','focus'):
                    value=record['visibility'][side][metric]
                    assert (value is None and metric!='area') or 0<=value<=1
        original=pixels(take,f,(512,512))
        old,new=pixels(base,a,SIZE),pixels(clock,b,SIZE)
        counts.append(difference(old,new,tag['screen'],k))
        uv,_,step=model.project(signals[k,4],lag[k])
        assert step==f['step'] and step>.12 and hashlib.sha256(uv.tobytes()).hexdigest()==maps[str(k)]
        support+=protected(original,old,new,shift,k,full(uv),alpha,iris['apertures'],target[2]['mouth'])
        angles.append(hand.angle(new,'png',k))
    n=plan['frames']
    png=trajectory(angles,tag['start'],'png')
    h264=trajectory(video_angles(clock/'film.mp4',hand,n),tag['start'],'h264')
    eyes1,eyes2,mouth,face,opaque=support.tolist()
    return dict(frames=n,clock=tag,changed_pixels=sum(counts),peak_pixels=max(counts),outside=0,
                eyes=[eyes1,eyes2],mouth=mouth,face=face,opaque=opaque,actor_changes=0,
                png=png,h264=h264,aac_packets=variant['export']['packets'])

def self_test():
    refusals=[]
    def reject(reason,fn,*args):
        try:
            fn(*args)
        except AssertionError as exc:
            assert exc.args[0][0]==reason,str(exc)
            refusals.append(reason)
        else:
            raise AssertionError('accepted '+reason)

    # Analytic 2.4 px stroke over warm enamel. Include midnight,
    # subpixel centring and chroma subsampling, without a movie or assets.
    image=np.zeros((SIZE[1],SIZE[0],3),np.uint8)
    patch=image[:224,:224]
    screen=(111.25,110.75,100.)
    hand=Hand(screen)
    y,x=np.mgrid[:224,:224]+.5
    x-=screen[0]
    y-=screen[1]
    enamel=np.array([235,212,165])
    ink=np.array([225,24,28])
    def stroke(degrees,subsample=False):
        a=np.radians(degrees)
        along=x*np.sin(a)-y*np.cos(a)
        width=abs(x*np.cos(a)+y*np.sin(a))
        cover=np.clip(1.7-width,0,1)*((along>25)&(along<76))
        patch[:]=enamel+cover[...,None]*(ink-enamel)
        if subsample:
            yuv=cv2.cvtColor(patch,cv2.COLOR_RGB2YUV_I420)
            patch[:]=cv2.cvtColor(yuv,cv2.COLOR_YUV2RGB_I420)
        return hand.angle(image,'420' if subsample else 'rgb',0)

    start=86399
    ticks=np.arange(160)
    degrees=-6+.3*ticks
    rgb=trajectory([stroke(a) for a in degrees],start,'png')
    yuv=trajectory([stroke(a,True) for a in degrees],start,'h264')
    for angle in range(0,360,15):
        assert abs((stroke(angle)-angle+180)%360-180)<LIMITS['png']
        assert abs((stroke(angle,True)-angle+180)%360-180)<LIMITS['h264']
    patch[:]=enamel
    reject('missing red hand',hand.angle,image,'png',0)
    reject('wrong angle',trajectory,[stroke(90),stroke(90.3)],0,'png')
    reject('wrong angle',trajectory,[stroke(-6-.3*k) for k in ticks],start,'h264')
    reject('wrong speed',trajectory,degrees+.02*(ticks-80),start,'png')

    old=np.zeros_like(image)
    new=old.copy()
    # Include the exact edge, then move one pixel beyond it.
    region=(245.5,245.5,100.)
    new[245,424,2]=1
    assert difference(old,new,region,0)==1
    new[245,425,2]=1
    reject('outside dial',difference,old,new,region,0)
    new.fill(0)
    alpha=np.ones((512,512),'f')
    alpha[100,220]=.5
    lookup=np.indices((512,512),dtype='f')[::-1].transpose(1,2,0)+.5
    eyes=[(200.5,180.5,20,6,0),(300.5,180.5,20,6,0)]
    mouth=(250.5,280.5,38,0)
    # A sideways turn sends a lateral pixel back to the actor's face.
    lookup[100,90,0]=220.5
    for shift in (-64,384):
        args=(old[:,:512],old,new,shift,0,lookup,alpha,eyes,mouth)
        protected(*args)
        for reason,i,j in [('changed feature',180,200),('changed feature',280,250),
                           ('changed face',100,90),('changed opaque actor',400,240)]:
            new[i,j+shift,2]=1
            reject(reason,protected,*args)
            new[i,j+shift,2]=0
    return dict(synthetic_rgb=rgb,synthetic_420=yuv,refusals=refusals)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    if sys.argv[1:]==['--self-test']:
        result=self_test()
    else:
        parser=argparse.ArgumentParser(description=__doc__)
        for name in ('exe','night','take','base','clock'):
            parser.add_argument(name,type=Path)
        args=parser.parse_args()
        result=audit(*(v.resolve() for v in vars(args).values()))
    print(json.dumps(result,separators=(',',':')))
