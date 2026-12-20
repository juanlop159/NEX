"""Offline Eli regression for the 'vivo' direction, using two square takes.

These screen windows and blink times belong to the 160-frame platform fixture.
Compare the same original night on the same renderer backend. A measured
difference in an eye window is not a biometric or perceptual quality score.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from acting_movie import frames,picture,read,sha,wav
from wide_export import FFMPEG,audio_hash,movie,packets

N=160
SIZE=(512,512)
LINE='izq15 duda der12 alerta frente calma pad'
LIGHT=range(50,61)
ALERT=(79,80)


def check_pair(old,new):
    assert old['plan']['line']==LINE and new['plan']['line']==LINE+' vivo','expected Eli control and vivo'
    assert old['version']=='nex-directed/1' and old['preview'] is False
    assert old['eyelid'] and old['reflections'] and old['iris'] and old['volume']
    for key in ('version','source','parent','stages','backend','cue','rain','side','minimum_step',
                'alignment','iris','volume','reflections','eyelid','preview'):
        assert old[key]==new[key],('different source, geometry or treatment',key)
    assert old['audio']['stems']==new['audio']['stems'],'different audio'
    for key in ('nex','decoder'):
        assert old['programs'][key]==new['programs'][key],key
    assert old['plan']['unet']==0 and old['plan']['frames']==N and old['plan']['fps']==20
    assert old['plan']['accent']==52 and old['plan']['turns']==[-15,12,0]
    for name,exception in (('plan','line'),('timing','blinks')):
        for key,value in old[name].items():
            if key!=exception:
                assert new[name][key]==value,(name,key)
    assert old['timing']['blinks']==[54,79,132] and new['timing']['blinks']==[54,91,132]
    assert set(new['volume']['maps'])==set(map(str,range(N)))
    for k,(a,b) in enumerate(zip(old['frames'],new['frames'],strict=True)):
        assert a['tick']==b['tick']==k and a['step']==b['step'] and a['signal']==b['signal'],k
        x,y=a['controls'],b['controls']
        assert len(x)==len(y)==10 and x[:8]+x[9:]==y[:8]+y[9:],('changed acting',k)
    before,after=[np.array([row['controls'][8] for row in v['frames']]) for v in (old,new)]
    assert np.flatnonzero(before>=.86).tolist()==[54,55,79,80,132,133]
    # Asymmetric 20 Hz blink spans ticks -2..+3. Keep the entire waveform.
    expected=before.copy()
    expected[89:95]=before[77:83]
    expected[77:83]=0
    assert np.array_equal(after,expected) and not after[73:87].any(),'wrong blink envelope'


def inspect(path,doc):
    assert sha(path/'cue.json')==doc['cue']
    frames(path,doc,N)
    wav(path,doc,N,doc['plan']['accent'])
    film=path/'film.mp4'
    sound=packets(film,N,SIZE)
    windows={'png':{},'h264':{}}
    args=[*FFMPEG,*movie(film),'-map','0:v:0','-fps_mode','passthrough','-pix_fmt','rgb24',
          '-threads','1','-f','rawvideo','-']
    peak=0.
    with subprocess.Popen(args,stdout=subprocess.PIPE) as pipe:
        try:
            for k in range(N):
                data=pipe.stdout.read(512*512*3)
                assert len(data)==512*512*3,('truncated H.264',k)
                video=np.frombuffer(data,np.uint8).reshape(512,512,3)
                with Image.open(picture(path,k),formats=['PNG']) as image:
                    assert image.mode=='RGB' and image.size==SIZE
                    png=np.asarray(image)
                error=float(abs(np.subtract(png,video,dtype=np.int16)).mean())
                assert error<5,('decoded frame MAE',k,error)
                peak=max(error,peak)
                for medium,rgb in (('png',png),('h264',video)):
                    if k==0 or k in LIGHT:
                        windows[medium][k]=rgb[117:150,281:306].copy()
                    if k in ALERT:
                        windows[medium][k]=rgb[135:201,205:391].copy()
            assert not pipe.stdout.read(1) and pipe.wait(timeout=30)==0
        finally:
            if pipe.poll() is None:
                pipe.kill()
    return sound,windows,peak


def forehead(samples):
    rgb=np.stack([samples[k] for k in LIGHT])
    red=rgb[:,:,:,0]
    assert red.shape==(11,33,25)
    clipped=(red==255).mean((1,2))
    mean=red.mean((1,2))
    spread=red.std((1,2))
    return dict(clip_fraction=float(clipped.mean()),max_frame_clip=float(clipped.max()),
                min_frame_red=float(mean.min()),min_frame_std=float(spread.min()),
                min_red_gain=float(mean.min()-samples[0][:,:,0].mean()),
                mean_rgb=rgb.mean((0,1,2)).tolist())


def compare(a,b,medium):
    before,after=forehead(a),forehead(b)
    if medium=='png':
        assert before['clip_fraction']==1,'fixture did not reproduce forehead clipping'
        assert after['max_frame_clip']<.01,'clipped forehead'
        assert after['min_frame_std']>0,'flat forehead'
    else:
        # A codec can replace a fully saturated patch with 254 or 253.
        # Compare the delivered signal against its own compressed control.
        assert after['clip_fraction']<before['clip_fraction'],'no reduction in compressed clipping'
    assert after['min_frame_red']>220 and after['min_red_gain']>=40,'missing passing light'
    change={}
    for k in ALERT:
        delta=abs(np.subtract(a[k],b[k],dtype=np.int16))
        assert delta.shape==(66,186,3)
        # Count visible changes in both halves, excluding compression noise.
        counts=[int((region.max(2)>=12).sum()) for region in np.split(delta,2,axis=1)]
        assert min(counts)>0,('unchanged eye region',medium,k)
        change[k]=dict(mae=float(delta.mean()),max_delta=int(delta.max()),pixels_ge12=counts)
    return dict(control=before,vivo=after,eye_windows=change)


def audit(base,variant):
    old,new=[read(p/'result.json') for p in (base,variant)]
    check_pair(old,new)
    first,a,e1=inspect(base,old)
    second,b,e2=inspect(variant,new)
    assert first==second,'different AAC packets or timing'
    return dict(frames=N,source=old['source'],mp4=[d['exports']['film.mp4'] for d in (old,new)],
                yaw=old['plan']['turns'],unchanged_maps=N,blinks=[d['timing']['blinks'] for d in (old,new)],
                packets=len(first[1]),aac_packets_sha256=audio_hash(first),samples=N*2400,
                max_frame_mae=[e1,e2],png=compare(a['png'],b['png'],'png'),
                h264=compare(a['h264'],b['h264'],'h264'))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control',type=Path)
    parser.add_argument('variant',type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.control,args.variant),separators=(',',':'),allow_nan=False))
