"""Audit the 14-second jazz counterpose against the original smiling take.

The crop and thresholds belong to this composition only. A pale band and
local dark minima are visual diagnostics, not emotion or identity scores.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from acting_gesture_movie import frame
from acting_movie import frames,read,sha,wav
from acting_platform_movie import decode
from wide_export import audio_hash,packets

N=280
HOLDS={'alert':(28,42),'doubt':(98,182),'smile':(238,252)}


def compare(a,b):
    assert 'matiz' not in a and b.get('matiz',{}).get('version')=='nex-contact/1', \
        'expected untreated control then a contact take'
    assert a['version']=='nex-directed/1' and a['preview'] is False
    assert a['eyelid'] and a['reflections'] and len(a['iris']['apertures'])==2
    assert a['stages'][0]['stage']=='actor' and a['stages'][0]['receipt']==a['parent']
    assert set(a['volume']['maps'])==set(map(str,range(N)))
    plan=a['plan']
    assert plan['line']=='der17 alerta izq15 dudax2 frente sonrie cuerdas largo gesto'
    assert (plan['frames'],plan['fps'],plan['samples'],plan['unet'])==(N,20,2400*N,0)
    assert plan['turns']==[17,-15,0] and plan['beats']==[28,98,238] and plan['accent']==91
    assert a['timing']['blinks']==[18,77,161,225,260]
    for key in ('source','parent','version','stages','backend','cue','timing','rain','side','plan',
                'minimum_step','alignment','iris','volume','reflections','eyelid','preview','gesture'):
        assert a[key]==b[key],('different take',key)
    for key in ('nex','decoder'):
        assert a['programs'][key]==b['programs'][key],key
    assert a['audio']['stems']==b['audio']['stems'],'changed PCM'
    assert len(a['frames'])==len(b['frames'])==N
    for k,(left,right) in enumerate(zip(a['frames'],b['frames'],strict=True)):
        assert left['tick']==right['tick']==k and left['step']==right['step'],k
        assert left['signal']==right['signal'],('changed light or angle',k)
        assert len(left['controls'])==10 and left['controls']==right['controls'],('changed pose',k)
    closed=[k for k,f in enumerate(a['frames']) if f['controls'][8]>=.86]
    assert closed==[18,19,77,78,161,162,225,226,260,261]
    return closed


def inspect(folder,doc):
    assert sha(folder/'cue.json')==doc['cue']
    frames(folder,doc,N)
    wav(folder,doc,N,91)
    return packets(folder/'film.mp4',N,(512,512))


def measure(rgb,x):
    r,g,b=np.moveaxis(rgb[252:292,x-22:x+23],2,0)
    band=(g>=.68*r)&(b>=.57*r)&(g>=90)
    # Vertical run lengths, reset independently for each column.
    rows=np.arange(1,41)[:,None]
    runs=rows-np.maximum.accumulate(np.where(band,0,rows),axis=0)
    return int(band.sum()),int(np.median(runs.max(axis=0)))


def corners(rgb,x):
    patch=rgb[240:280,x-57:x+58].astype(np.uint8)
    gray=cv2.GaussianBlur(cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY),(5,5),.9)
    result=[]
    for lo,hi in ((-55,-32),(32,56)):
        side=gray[2:38,57+lo:57+hi]
        i,j=map(int,np.unravel_index(side.argmin(),side.shape))
        result.append(dict(x=x+lo+j,y=242+i,contrast=float(side.mean()-side.min()),
                           edge=i in (0,35) or j in (0,hi-lo-1)))
    return result


def summarize(label,rows):
    # Axes are time, take (control/variant), and measure (area/height).
    data=np.array(rows)
    assert data.shape==(N,2,2)
    control=data[:,0].min(axis=0)
    assert control[0]>=531 and control[1]>=14,('control not persistently smiling',label,control)
    holds={}
    for name,(first,last) in HOLDS.items():
        original,changed=data[first:last+1].transpose(1,2,0)
        ratio=changed[0]/original[0]
        if name=='smile':
            ok=(10*changed[0]>=9*original[0])&(changed[1]>=12)
        else:
            ok=(4*changed[0]<=original[0])&(changed[1]<=3)
        assert ok.all(),('failed mouth hold',label,name,(np.flatnonzero(~ok)+first).tolist())
        holds[name]=dict(ticks=[first,last],max_area_ratio=float(ratio.max()),
                         min_area_ratio=float(ratio.min()),height=[int(changed[1].min()),int(changed[1].max())])
    area=data[212:239,1,0]
    return dict(control_min=control.tolist(),holds=holds,area_212_238=area.tolist(),
                peak_area_step=int(abs(np.diff(area)).max()))


def audit(control,variant):
    a,b=[read(folder/'result.json') for folder in (control,variant)]
    closed=compare(a,b)
    key=variant/'matiz'
    assert sha(key/'result.json')==b['matiz']['key']
    pose=read(key/'result.json')
    assert pose['request']['parent']==a['parent'] and pose['review'] is False
    assert pose['sha256']==sha(key/'rest.f32') and pose['image']==sha(key/'rest.png')
    audio=inspect(control,a)
    assert audio==inspect(variant,b) and len(audio[1])==658,'changed AAC content or clock'
    digests=[hashlib.sha256(),hashlib.sha256()]
    worst=[0.,0.]
    samples={}
    png,video=[],[]
    with decode(control) as one,decode(variant) as two:
        for k,f in enumerate(a['frames']):
            p,v,u=frame(control,k,one,digests[0])
            q,w,t=frame(variant,k,two,digests[1])
            worst=[max(worst[0],u),max(worst[1],t)]
            x=262+round(90*np.sin(np.deg2rad(f['signal'][4])))
            delta=(p!=q).any(axis=2)
            if 238<=k<=252:
                assert not delta.any(),('original smile changed',k)
            delta[236:322,x-80:x+81]=False
            assert not delta.any(),('PNG change outside mouth',k)
            png.append((measure(p,x),measure(q,x)))
            video.append((measure(v,x),measure(w,x)))
            if k in a['plan']['beats']:
                samples[k]=dict(png=[corners(p,x),corners(q,x)],h264=[corners(v,x),corners(w,x)])
    return dict(frames=N,source=a['source'],actor=a['stages'][0]['image'],unchanged_maps=N,
                closed=closed,yaw=a['plan']['turns'],exact_smile=[238,252],outside_pixels=0,
                packets=len(audio[1]),samples=N*2400,aac_packets_sha256=audio_hash(audio),
                png_rgb_sha256=[h.hexdigest() for h in digests],max_frame_mae=worst,
                mp4=[doc['exports']['film.mp4'] for doc in (a,b)],corners=samples,
                png=summarize('png',png),h264=summarize('h264',video))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control',type=Path)
    parser.add_argument('variant',type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.control,args.variant),separators=(',',':'),allow_nan=False))
