"""Compare two square --cine takes across a change to glints.py alone."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import wave

import numpy as np

from acting_movie import decode,frames,picture,read,sha,stream,wav
from acting_wide_identity import pixels,projected
from performance import compile_take,fingerprint,identity,matte,rigged_head
from registration import register
from transport import Volume,response
from nocturne import full
from wide_export import audio_hash,packets

SIZE=(512,512)
GLINTS='tools/acting/glints.py'
# The pre-change renderer used for the two control takes (PR 233).
ORIGINAL='f6f1270e9c9c6abf47d5fcfd931462bcf9349331cdc0d4bd8bd6b83fa2dabcbb'


def programs(old,new,current):
    assert new==current,'wrong variant renderer'
    director=dict(current['director'])
    assert director[GLINTS]!=ORIGINAL,'unchanged renderer'
    director[GLINTS]=ORIGINAL
    assert old==dict(current,director=director),'unrelated renderer change'


def aperture(x,y,box,row):
    # Check the actual open interval between the rotated lids in neutral
    # coordinates. Even corners within the eye bounding box are protected.
    cx,cy,w,h,roll=box
    c,s=np.cos(roll),np.sin(roll)
    along=(x-cx)*c+(y-cy)*s
    across=(y-cy)*c-(x-cx)*s
    arch=h*(1-(along/w)**2)
    upper=arch*(1.85*row[8]+.21*row[5]-1)
    lower=arch*(1-.47*row[5]-.08*row[6])
    return (arch>0)&(upper<across)&(across<lower)


def difference(old,new,lookup,eyes,mouth,row,beam,k):
    changed=np.any(old!=new,axis=2)
    count=int(changed.sum())
    if row[8]>=.86 or beam<=.18 or beam>=.82:
        assert not count,('protected frame',k)
    left,right,lips=projected(lookup,eyes,mouth)
    assert left.any() and right.any() and lips.any(),('lost feature',k)
    assert not (changed&lips).any(),('changed mouth',k)
    # Every changed screen pixel must map to exactly one open eye.
    x,y=lookup[changed].T
    a,b=[aperture(x,y,box,row) for box in eyes]
    assert (a^b).all(),('outside aperture',k,int((~(a^b)).sum()))
    delta=np.subtract(new[changed],old[changed],dtype=np.int16)
    return (count,int(a.sum()),int(b.sum()),int(abs(delta).max(initial=0)),int(lips.sum()))


def summarize(rows,turns):
    count,left,right,peak,mouth=np.array(rows,dtype=np.int64).T
    def stats(mask):
        return dict(frames=int(mask.sum()),changed_frames=int(np.count_nonzero(count[mask])),
                    changed_pixels=int(count[mask].sum()),peak_pixels=int(count[mask].max(initial=0)),
                    max_channel_delta=int(peak[mask].max(initial=0)),
                    eye_changes=[int(left[mask].sum()),int(right[mask].sum())])
    by_turn={name:stats(mask) for name,mask in
             [('negative',turns<0),('zero',turns==0),('positive',turns>0)]}
    assert count[turns!=0].any(),('no change during turn',)
    return dict(**stats(np.ones(len(rows),bool)),by_turn=by_turn,
                yaw=[float(turns.min()),float(turns.max())],peak_frame=int(peak.argmax()),
                outside=0,mouth_pixels=int(mouth.sum()),mouth_changes=0)


def movie(path,doc,plan,cue):
    n=plan['frames']
    assert doc['cue']==sha(path/'cue.json') and read(path/'cue.json')==cue
    assert set(path.glob('frame_*.png'))=={picture(path,k) for k in range(n)}
    frames(path,doc,n)
    wav(path,doc,n,plan['accent'])
    with wave.open(str(path/'resonance.wav'),'rb') as sound:
        assert stream(path/'film.avi','0:a','s16le')==sound.readframes(n*2400)
    # Lossy video is checked against its own PNGs. Exact spatial
    # invariance applies to the lossless frames before compression.
    return packets(path/'film.mp4',n,SIZE),decode(path,n)


def audit(exe,night,base,variant):
    old,new=[read(d/'result.json') for d in (base,variant)]
    programs(old['programs'],new['programs'],fingerprint(exe))
    for key in ('version','source','parent','stages','backend','plan','timing','cue',
                'rain','side','minimum_step','alignment','iris','volume','reflections','eyelid','preview'):
        assert old[key]==new[key],key
    assert new['version']=='nex-directed/1' and new['preview'] is False
    assert new['eyelid'] is True and new['reflections'] is True and new['volume'] and new['iris']
    assert new['source']==sha(night/'result.json')
    assert old['audio']['stems']==new['audio']['stems']
    meta,stages,face,alignment,scene,target=identity(SimpleNamespace(nex=exe,source=night))
    assert new['stages']==stages and new['alignment']==alignment and new['backend']==target[5]
    assert all(new[key]==meta[key] for key in ('parent','rain','side'))
    actor=night/'assets/actor/subject.png'
    rig=target[2]
    _,_,iris=register(exe,actor,rig,face['style'],alignment)
    assert new['iris']==iris and len(iris['apertures'])==2
    plan,timing,controls,signals,cue=compile_take(exe,new['plan']['line'],meta['side'],meta['seed'],meta['rain'])
    assert plan==new['plan'] and plan['unet']==0 and timing==new['timing']
    n=plan['frames']
    assert n in (160,280)
    head,protect=rigged_head(rig,matte(exe,scene))
    model=Volume(head,protect,actor)
    turns=signals[:-1,4]
    lag=response(exe,signals[:,4])[:-1]
    maps=new['volume']['maps']
    assert set(maps)==set(map(str,range(n)))
    assert dict(model.audit(turns,lag),maps=maps)==new['volume']
    rows=[]
    closed=[]
    bright=[]
    dim=[]
    for k,(a,b,row,s) in enumerate(zip(old['frames'],new['frames'],controls[:-1],signals[:-1],strict=True)):
        for f in (a,b):
            assert type(f['tick']) is int and f['tick']==k
            assert f['controls']==row.tolist() and f['signal']==s.tolist(),('changed score',k)
        uv,_,step=model.project(turns[k],lag[k])
        assert step==a['step']==b['step'] and step>.12
        assert hashlib.sha256(uv.tobytes()).hexdigest()==maps[str(k)]
        if row[8]>=.86:
            closed.append(k)
        if s[2]>=.82:
            bright.append(k)
        if s[2]<=.18:
            dim.append(k)
        if row[8]>=.86 or s[2]<=.18 or s[2]>=.82:
            assert a['sha256']==b['sha256'],('protected PNG',k)
        rows.append(difference(pixels(base,a,SIZE),pixels(variant,b,SIZE),full(uv),
                               iris['apertures'],rig['mouth'],row,s[2],k))
    assert closed and bright and dim
    result=summarize(rows,turns)
    aac,first=movie(base,old,plan,cue)
    other,second=movie(variant,new,plan,cue)
    assert sha(base/'resonance.wav')==sha(variant/'resonance.wav'),'changed WAV'
    assert aac==other,'changed AAC or timing'
    assert first['rgb']!=second['rgb'] and old['exports']['film.mp4']!=new['exports']['film.mp4']
    return dict(**result,closed=closed,dim=dim,bright=bright,source=new['source'],iris=iris['status'],
                aac_packets=len(aac[1]),aac_sha256=audio_hash(aac),samples=n*2400,
                base=first,variant=second,mp4=new['exports']['film.mp4'])


def self_test():
    refusals=[]
    def reject(reason,fn,*args):
        try:
            fn(*args)
        except AssertionError as exc:
            why=exc.args[0]
            assert (why[0] if isinstance(why,tuple) else why)==reason,str(exc)
            refusals.append(reason)
        else:
            raise AssertionError('accepted '+reason)

    current=dict(director={GLINTS:'changed','other':'fixed'},nex='same')
    control=dict(director={GLINTS:ORIGINAL,'other':'fixed'},nex='same')
    programs(control,current,current)
    reject('unrelated renderer change',programs,dict(control,nex='different'),current,current)
    reject('unchanged renderer',programs,control,control,control)
    # Both eyes moved 12 pixels right. Use a one-channel difference
    # of one code value as well as a full-scale negative difference.
    old=np.zeros((64,96,3),np.uint8)
    old[20,70,1]=255
    new=old.copy()
    lookup=np.indices(old.shape[:2],dtype='f')[::-1].transpose(1,2,0)
    lookup[...,0]-=12
    row=np.zeros(10)
    eyes=[(20,20,10,4,0),(58,20,10,4,0)]
    args=old,new,lookup,eyes,(38,43,10,0),row
    fixed=difference(*args,0,0)
    reject('no change during turn',summarize,[fixed],np.array([-16.]))
    new[20,32,0]=1
    new[20,70,1]=0
    changed=difference(*args,.5,1)
    assert changed[:4]==(2,1,1,255)
    reject('no change during turn',summarize,[fixed,changed],np.array([-16.,0.]))
    reject('protected frame',difference,*args,.18,1)
    reject('protected frame',difference,*args,.82,1)
    row[8]=.86
    reject('protected frame',difference,*args,.5,1)
    row[8]=.65
    reject('outside aperture',difference,*args,.5,1)
    row[8]=0
    for y,x,reason in [(20,20,'outside aperture'),(16,32,'outside aperture'),
                       (17,40,'outside aperture'),(43,50,'changed mouth'),(0,0,'outside aperture')]:
        new[y,x,2]=1
        reject(reason,difference,*args,.5,1)
        new[y,x,2]=0
    return dict(positive=summarize([changed,fixed],np.array([17.,0.])),refusals=refusals)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    if sys.argv[1:]==['--self-test']:
        result=self_test()
    else:
        parser=argparse.ArgumentParser(description=__doc__)
        for name in ('exe','night','base','variant'):
            parser.add_argument(name,type=Path)
        args=parser.parse_args()
        result=audit(*(v.resolve() for v in vars(args).values()))
    print(json.dumps(result,separators=(',',':')))
