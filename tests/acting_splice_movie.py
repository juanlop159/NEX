"""Audit a moving cut against two directed clocks and the original stereo samples."""
import argparse
import json
from pathlib import Path
import subprocess
import wave

import numpy as np
from PIL import Image

from acting_movie import sha
from acting_splice import reference
from panorama import View
from delivery import clock,listen,pictures
from wide_export import FFMPEG,movie


def samples(folder):
    with wave.open(str(folder),'rb') as f:
        assert f.getparams()[:3]==(2,2,48000)
        return np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').reshape(-1,2)


def audio(left,right,pcm,i,j):
    # Independent continuous-time raised cosine. The production solver
    # interpolates 257 knots. The theoretical full-scale deviation including
    # int16 rounding is below 1.12 units, even for opposing channels.
    start=i*2400-9600
    stop=start+19200
    assert len(pcm)==i*2400+len(right)-j*2400
    np.testing.assert_array_equal(pcm[:start],left[:start])
    np.testing.assert_array_equal(pcm[stop:],right[j*2400+9600:])
    b=right[j*2400-9600:j*2400+9600].astype(float)
    a=left[start:stop].astype(float)
    w=np.sin(np.linspace(0,np.pi/2,19200))[:,None]**2
    residual=float(np.abs(pcm[start:stop]-a-w*(b-a)).max())
    assert residual<=1.12,residual
    return residual


def scan(v):
    return np.array([[v.turns[k],*v.poses[k,[0,1,8,2,3]]] for k in range(v.n)])


def join(a,b,i,j):
    before=a[i-1,0]-a[i-2,0]
    across=b[j,0]-a[i-1,0]
    after=b[j+1,0]-b[j,0]
    return dict(yaw_step=float(across),gaze_step=float(b[j,1]-a[i-1,1]),
                speed_error=float(abs(across-before)+abs(after-across)))


def check(exe,first,take,second,other,preview,out,decoded):
    doc,initial=[json.loads((p/'result.json').read_bytes()) for p in (out,preview)]
    assert doc['version']=='nex-splice/1' and initial['preview'] and not doc['preview']
    for key in ('plan','light','actor','sources','programs','photos','version','unet'):
        assert doc[key]==initial[key],key
    va=View(exe,first,take,[0,0,0])
    vb=View(exe,second,other,[0,0,0])
    assert va.doc['stages'][0]['image']==vb.doc['stages'][0]['image']==doc['actor']
    assert va.doc['stages'][2]['image']!=vb.doc['stages'][2]['image']
    assert va.doc.get('matiz',{}).get('key')==vb.doc.get('matiz',{}).get('key')
    assert va.doc['plan']['line']!=vb.doc['plan']['line']
    a,b=scan(va),scan(vb)
    expected=reference(a,b)
    plan=doc['plan']
    np.testing.assert_allclose([plan[k] for k in ('cut','enter','choices','cost')],expected,
                               atol=1e-11,rtol=0)
    i,j=map(int,expected[:2])
    assert expected[2]>0
    n=i+len(b)-j
    assert plan['frames']==n==len(doc['sequence'])
    anchors=[va.camera['x'],vb.camera['x']]
    assert anchors==plan['anchors'] and plan['anchor']==min(anchors,key=lambda x:abs(x-192))
    for idx,v in enumerate([va,vb]):
        src=doc['sources'][idx]
        assert src['night']==v.source and src['take']==v.movie and src['frames']==v.n
        assert src['wide']==dict(v.camera,x=plan['anchor'])
    for k,record in enumerate(doc['sequence']):
        s,tick=(0,k) if k<i else (1,k-i+j)
        frame=(va if s==0 else vb).records[tick]
        assert record[:4]==[k,s,tick,frame['sha256']]
    ticks=[0,*range(i-3,i+3),n-1]
    assert ticks==doc['photos'] and [doc['sequence'][k] for k in ticks]==initial['sequence']
    assert set(doc['files'])=={f'{k}.png' for k in ticks}|{'film.mp4','mix.wav'}
    for name,checksum in doc['files'].items():
        assert sha(out/name)==checksum
    for k in ticks:
        name=f'{k}.png'
        assert sha(preview/name)==sha(out/name)==doc['sequence'][k][-1]
    proof=doc['export']
    assert proof['frames']==n and proof['samples']==n*2400
    assert 0<=proof['last_frame_mae']<=proof['max_frame_mae']<5
    assert clock(out/'film.mp4',n)[:2]==(proof['aac'],proof['packets'])
    waveforms=[samples(f/p) for f,p in [(take,'resonance.wav'),(other,'resonance.wav'),(out,'mix.wav')]]
    error=audio(*waveforms,i,j)
    broken=waveforms[-1].copy()
    broken[i*2400,0]^=4096
    try:
        audio(*waveforms[:2],broken,i,j)
    except AssertionError:
        pass
    else:
        raise AssertionError('bad crossfade passed')
    audible=listen(out,n)
    errors=pictures(out,ticks)
    if decoded:
        decoded.mkdir()
        subprocess.run([*FFMPEG,'-n',*movie(out/'film.mp4'),'-map','0:v:0','-vf',
                        f'select=between(n\\,{i-1}\\,{i})','-fps_mode','passthrough',
                        '-threads','1','-start_number','0',decoded/'%d.png'],check=True,timeout=60)
        for pos in (0,1):
            with Image.open(decoded/f'{pos}.png') as img:
                assert img.size==(896,504) and img.mode=='RGB'
    return dict(frames=n,cut=i,enter=j,choices=int(expected[2]),audio_max_units=error,
                relative_error=audible,maximum_still_mae=max(errors),anchors=anchors,anchor=plan['anchor'],
                selected=join(a,b,i,j),middle=join(a,b,len(a)//2,len(b)//2),
                audio_packets=proof['packets'],mp4=doc['files']['film.mp4'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('exe','night','take','next_night','next_take','preview','out'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--decoded',type=Path)
    if not __debug__:
        parser.error('enable assertions')
    args=parser.parse_args()
    print(json.dumps(check(args.exe.resolve(),args.night,args.take,args.next_night,args.next_take,
                           args.preview,args.out,args.decoded),allow_nan=False))
