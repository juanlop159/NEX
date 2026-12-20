"""Compare a finished Viaje with its lighthouse version, independently of the effect.

Limits set from the unlit 896 x 504 control. For both PNG and H.264, require
two RGB MAE jumps >=10 on x[608:880] at frames 77 and 225 only. Between
those cuts the 9 x 9 lens at (749,60) must gain >=30 red levels at peak
and vary by >=10. On water x[683:809] y[250:323], require a 99th percentile
of per-pixel temporal standard deviation >=3 and >=1.5 after removing
uniform changes and one fixed pattern with arbitrary changing intensity.
At least 20 steps must move the local 99th percentile by >=2 levels.
On the original H.264 this water has temporal p99 of 0.24. At the rocks,
house and distant sky require RGB MAE <=2 in PNG and <=4 in H.264 at each
tick. Protect face and both eyes exactly in all PNGs. Require the other
132 PNG frames to match in full. This tests localized variation in this
shot, not the physical correctness of wave propagation.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from acting_journey_movie import N,WINDOW,mae
from acting_platform_movie import decode,frame,metadata,sha,verify
from wide_export import SIZE,audio_hash

START,END=77,225
LENS=np.s_[56:65,745:754]
WATER=np.s_[250:323,683:809]
SHORE=np.s_[337:382,692:790]
FIXED=dict(rock=np.s_[425:480,692:864],house=np.s_[112:141,640:704],sky=np.s_[12:76,486:550])
# Fixed envelopes cover both extremes of the horizontal head turn.
PROTECTED=dict(face=np.s_[100:315,78:360],left_eye=np.s_[137:208,90:208],right_eye=np.s_[137:208,208:350])


def plans(old,new):
    recipe,update=old['request'],new['request']
    beacon=update.get('beacon')
    assert 'beacon' not in recipe and isinstance(beacon,dict) and beacon['slot']==2,'expected lighthouse in slot 2'
    assert recipe['version']=='nex-wide-plan/1' and recipe['unet']==0
    assert recipe['frames']==N and recipe['fps']==20 and tuple(recipe['size'])==SIZE
    assert recipe['camera']['x']==-32 and recipe['journey']['cuts']==[START,END]
    assert len(recipe['journey']['scenes'])==2 and 'lighthouse' in recipe['journey']['scenes'][1]['place']
    before,after=recipe['programs'],update['programs']
    assert update==dict(recipe,programs=after,beacon=beacon),'different journey, camera or acting'
    assert after==dict(before,tools=after['tools']),'different actor renderer or host'
    for name,digest in before['tools'].items():
        if name not in ('plano','panorama.py','journey.py'):
            assert after['tools'][name]==digest,('changed unrelated tool',name)
    for doc in (old,new):
        assert doc['camera']==recipe['camera'] and doc['version']=='nex-panorama/1'
        assert doc['preview'] is False and doc['unet']==0 and len(doc['frames'])==N
        stamp=sha(json.dumps(doc['request'],sort_keys=True,separators=(',',':'),allow_nan=False).encode('ascii'))
        for k,row in enumerate(doc['frames']):
            assert row['tick']==k and row['camera']==stamp,('changed clock or plan',k)
            assert row['input']==old['frames'][k]['input'],('different actor frame',k)
    return beacon


def movement(water):
    # Measure the change from the corresponding unlit frame in RGB levels.
    # SVD via the small time-by-time Gram matrix removes the best single
    # pattern, even if it brightens and fades with an arbitrary waveform.
    x=np.asarray(water,dtype='f').reshape(len(water),-1)
    temporal=float(np.percentile(x.std(axis=0),99))
    x=x-x.mean(axis=0)
    x-=x.mean(axis=1,keepdims=True)
    steps=np.percentile(np.abs(np.diff(x,axis=0)),99,axis=1)
    mode=np.linalg.eigh(x@x.T)[1][:,-1]
    residual=x-np.outer(mode,mode@x)
    return dict(temporal_p99=temporal,residual_p99=float(np.percentile(residual.std(axis=0),99)),
                moving_steps=int((steps>=2).sum()),peak_step=float(steps.max()))


def surface(old,new,region):
    return np.subtract(new[region],old[region],dtype='f').mean(axis=2)


class Coast:
    def __init__(self,kind):
        self.kind=kind
        self.prev=None
        self.jumps=[[],[]]
        self.stable={key:0. for key in FIXED}
        self.lens=[]
        self.water=[]
        self.shore=[]
        self.face_peak=0.

    def sample(self,k,old,new):
        current=(old[WINDOW],new[WINDOW])
        if self.prev is not None:
            for last,now,hits in zip(self.prev,current,self.jumps,strict=True):
                step=mae(last,now)
                if step>=10:
                    hits.append((k,step))
        self.prev=tuple(p.copy() for p in current)
        if self.kind=='png':
            for name,box in PROTECTED.items():
                assert np.array_equal(old[box],new[box]),('changed portrait',k,name)
        self.face_peak=max(self.face_peak,mae(old[PROTECTED['face']],new[PROTECTED['face']]))
        if not START<=k<END:
            if self.kind=='png':
                assert np.array_equal(old,new),('changed other scene',k)
            return
        if self.kind=='png':
            if k==START:
                self.base=old[WINDOW].copy()
            assert np.array_equal(old[WINDOW],self.base),('moving control background',k)
        for key,region in FIXED.items():
            drift=mae(old[region],new[region])
            assert drift<=(2 if self.kind=='png' else 4),('unstable background',self.kind,k,key,drift)
            self.stable[key]=max(self.stable[key],drift)
        self.lens.append(np.subtract(new[LENS],old[LENS],dtype='f').mean(axis=(0,1)))
        self.water.append(surface(old,new,WATER))
        self.shore.append(surface(old,new,SHORE))

    def summary(self):
        for jumps in self.jumps:
            assert [k for k,_ in jumps]==[START,END],('changed visual cuts',self.kind,jumps)
        lens=np.asarray(self.lens)
        red=lens[:,0]
        assert len(red)==END-START and red.max()>=30 and np.ptp(red)>=10,('inactive lens',self.kind,red.min(),red.max())
        water=movement(self.water)
        assert water['temporal_p99']>=3 and water['residual_p99']>=1.5 and water['moving_steps']>=20, \
            ('no independent water movement',self.kind,water)
        return dict(original_jumps=self.jumps[0],lit_jumps=self.jumps[1],peak_stable_mae=self.stable,
                    face_mae_peak=self.face_peak,peak_rgb_gain=lens[red.argmax()].tolist(),
                    peak_tick=START+int(red.argmax()),red_range=float(np.ptp(red)),
                    water=water,near_shore=movement(self.shore))


def audit(original,lit):
    (a,h),(b,j)=[metadata(p) for p in (original,lit)]
    beacon=plans(a,b)
    paths,sound=verify(original,a,N)
    updated,track=verify(lit,b,N)
    assert sound==track and len(track[1])==658,'changed AAC or timestamps'
    before,after=hashlib.sha256(),hashlib.sha256()
    png,video=Coast('png'),Coast('h264')
    peak=0.
    with decode(original) as p,decode(lit) as q:
        for k,(path,dest) in enumerate(zip(paths,updated,strict=True)):
            old,reference,e1=frame(path,a['frames'][k],before,p)
            new,encoded,e2=frame(dest,b['frames'][k],after,q)
            peak=max(peak,e1,e2)
            png.sample(k,old,new)
            video.sample(k,reference,encoded)
    assert before.hexdigest()==a['export']['rgb'] and after.hexdigest()==b['export']['rgb']
    assert [metadata(p)[1] for p in (original,lit)]==[h,j],'changed manifest'
    return dict(frames=N,samples=N*2400,aac_packets=len(track[1]),aac_packets_sha256=audio_hash(track),
                original=h,lit=j,beacon=beacon,mp4=b['export']['mp4'],max_frame_mae=peak,
                unchanged_faces=N,unchanged_eyes=2*N,unchanged_other_frames=N-END+START,
                png=png.summary(),h264=video.summary())


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original',type=Path)
    parser.add_argument('lit',type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.original,args.lit),separators=(',',':'),allow_nan=False))
