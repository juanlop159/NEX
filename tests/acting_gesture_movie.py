"""Offline comparison of square 'vivo' and 'gesto' performances on the same set.

The windows follow approximate head translation. Their RGB deltas demonstrate
a local change surviving the codec, not the meaning or quality of an expression.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from acting_movie import frames,picture,read,sha,wav
from acting_platform_movie import decode
from wide_export import audio_hash,packets

N=160
SIZE=(512,512)
LINES={'izq15 duda der12 alerta frente calma pad':[-15,12,0],
       'der15 duda izq12 alerta frente calma pad':[15,-12,0]}


def check_pair(a,b):
    plan=a['plan']
    line=plan['line'].removesuffix(' vivo')
    assert line in LINES and plan['line']==line+' vivo' and plan['turns']==LINES[line]
    assert b['plan']==dict(plan,line=line+' gesto'),'expected a matching gesture'
    assert (plan['frames'],plan['fps'],plan['unet'],plan['samples'])==(N,20,0,2400*N)
    assert plan['beats']==[23,76,130] and plan['accent']==52
    assert a['version']=='nex-directed/1' and a['preview'] is False
    assert a['eyelid'] and a['reflections'] and len(a['iris']['apertures'])==2
    assert a['stages'][0]['receipt']==a['parent'] and a['stages'][0]['stage']=='actor'
    assert set(a['volume']['maps'])==set(map(str,range(N)))
    assert a['timing']['blinks']==[54,91,132]
    for key in ('source','parent','version','stages','backend','cue','timing','rain','side',
                'minimum_step','alignment','iris','volume','reflections','eyelid','preview'):
        assert a[key]==b[key],('different actor, timeline or treatment',key)
    for key in ('nex','decoder'):
        assert a['programs'][key]==b['programs'][key],key
    assert a['audio']['stems']==b['audio']['stems'],'different PCM stems'
    assert len(a['frames'])==len(b['frames'])==N
    assert a['frames'][0]['sha256']==b['frames'][0]['sha256'],'different opening frame'
    for k,(u,v) in enumerate(zip(a['frames'],b['frames'],strict=True)):
        assert u['tick']==v['tick']==k and u['step']==v['step'] and u['signal']==v['signal'],k
        assert len(u['controls'])==10 and u['controls']==v['controls'],('changed controls',k)
    closed=[k for k,f in enumerate(a['frames']) if f['controls'][8]>=.86]
    assert closed==[54,55,91,92,132,133]
    return closed


def inspect(folder,doc):
    assert sha(folder/'cue.json')==doc['cue']
    frames(folder,doc,N)
    wav(folder,doc,N,doc['plan']['accent'])
    return packets(folder/'film.mp4',N,SIZE)


def frame(folder,k,pipe,digest):
    with Image.open(picture(folder,k),formats=['PNG']) as im:
        assert im.mode=='RGB' and im.size==SIZE
        png=np.asarray(im,dtype=np.int16)
        digest.update(im.tobytes())
    raw=pipe.read(png.size)
    assert len(raw)==png.size,('short decode',folder.name,k)
    video=np.frombuffer(raw,np.uint8).reshape(png.shape).astype(np.int16)
    mae=float(np.abs(video-png).mean())
    assert mae<5,('decoded frame MAE',folder.name,k,mae)
    return png,video,mae


def regions(eyes,yaw,k):
    # Screen-space estimates from the control only. Keep the brow
    # and eye crops disjoint, and follow the same turn on both shots.
    left,right=eyes
    d=right[0]-left[0]
    assert d>0
    dx=d*np.sin(np.deg2rad(yaw))
    def box(x,y,w,top,bottom):
        x0,x1=round(x+dx-w*d),round(x+dx+w*d)
        y0,y1=round(y+top*d),round(y+bottom*d)
        assert 0<=x0<x1<=512 and 0<=y0<y1<=512
        return np.s_[y0:y1,x0:x1]
    x,y=(np.array(left[:2])+right[:2])/2
    yield 'face',box(x,y,1.5,-1,1.75)
    if 3<=k<=7:
        for side,(cx,cy,*_) in zip(('left','right'),eyes):
            yield 'onset_'+side,box(cx,cy,.19,-.08,.08)
    if 18<=k<=30 or 135<=k<=159:
        prefix='doubt' if k<=30 else 'calm'
        for side,(cx,cy,*_) in zip(('left','right'),eyes):
            yield prefix+'_brow_'+side,box(cx,cy,.31,-.36,-.09)
        yield prefix+'_mouth',box(x,y,.49,.85,1.25)


def measure(peaks,k,doc,png,video):
    yaw=doc['frames'][k]['signal'][4]
    windows=dict(regions(doc['iris']['apertures'],yaw,k))
    # Count only changes with matching polarity and channel between
    # the source and decoded files. Use the latitude control's 12-code
    # difference floor. Never count unrelated compression noise.
    delta=np.max(np.abs(png),axis=2)>=12
    delta[windows.pop('face')]=False
    assert not delta.any(),('change outside face',k)
    for name,region in windows.items():
        p,v=png[region],video[region]
        common=(np.sign(p)==np.sign(v))&(np.minimum(abs(p),abs(v))>=12)
        count=int(common.any(axis=2).sum())
        if name not in peaks or count>peaks[name]['shared']:
            peaks[name]=dict(tick=k,shared=count,png_mae=float(abs(p).mean()),h264_mae=float(abs(v).mean()))


def verify(peaks):
    for name in ('onset_left','onset_right','doubt_mouth','calm_mouth'):
        assert peaks[name]['shared']>0,('unchanged region',name)
    for cue in ('doubt','calm'):
        assert any(peaks[cue+'_brow_'+s]['shared'] for s in ('left','right')),('unchanged brows',cue)


def audit(control,variant):
    a,b=[read(p/'result.json') for p in (control,variant)]
    closed=check_pair(a,b)
    audio=inspect(control,a)
    assert audio==inspect(variant,b),'different AAC packets or timing'
    peaks={}
    first,second=hashlib.sha256(),hashlib.sha256()
    worst=[0.,0.]
    with decode(control) as one,decode(variant) as two:
        for k in range(N):
            p,v,x=frame(control,k,one,first)
            q,w,y=frame(variant,k,two,second)
            worst=[max(worst[0],x),max(worst[1],y)]
            measure(peaks,k,a,q-p,w-v)
    verify(peaks)
    return dict(frames=N,source=a['source'],actor=a['stages'][0]['image'],yaw=a['plan']['turns'],
                unchanged_maps=N,closed=closed,iris=a['iris']['status'],max_frame_mae=worst,
                packets=len(audio[1]),samples=N*2400,aac_packets_sha256=audio_hash(audio),
                png_rgb_sha256=[first.hexdigest(),second.hexdigest()],
                mp4=[d['exports']['film.mp4'] for d in (a,b)],windows=peaks)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control',type=Path)
    parser.add_argument('variant',type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.control,args.variant),separators=(',',':'),allow_nan=False))
