"""Independent 14-second journey audit for Luz and the #242 stage control.

Fixed before inspecting the candidate. On x[608:880], all 504 rows, the
two dry projected plates differ by 25.53 RGB levels on average. Their
distances to the control at ticks 0, 91 and 225 range from 33 to 40.
Require the correct plate in each PNG exactly and in H.264 at MAE <5.
In either format the runner-up must be at least 10 levels farther, and
the only consecutive-frame jumps >=10 must be the two blink cuts.
Protect the original face and eyes in every PNG. After cut two also
match the entire stage control exactly in PNG and within MAE <5 on decode.
These crops and the expected blink timings apply to this composition.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from acting_movie import frames as square_frames,picture,wav,sha as file_sha
from acting_platform_movie import decode,frame,metadata,sha,verify
from acting_stage_movie import FACE,protect
from wide_export import SIZE,audio_hash,packets

N=280
WINDOW=np.s_[:,608:880]


def blink_cuts(take,expected=N):
    # Group adjacent closed samples first. Target the last closure before
    # the next note and choose the earliest maximum within that episode.
    closure=[r['controls'][8] for r in take['frames']]
    assert len(closure)==expected and all(0<=v<=1 for v in closure)
    beats=take['plan']['beats']
    cuts=[]
    for a,b in zip(beats,beats[1:]):
        episodes=[]
        for k in range(a+1,b):
            if closure[k]>=.86:
                if not episodes or episodes[-1][-1]!=k-1:
                    episodes.append([])
                episodes[-1].append(k)
        assert episodes,('no eye closure between notes',a,b)
        cuts.append(max(episodes[-1],key=closure.__getitem__))
    return cuts


def plans(take,stamp,control,variant):
    recipe=control['request']
    update=variant['request']
    trip=update.get('journey')
    assert recipe.get('journey') is None and isinstance(trip,dict),'expected stage then journey'
    assert control['camera']==variant['camera']==recipe['camera']==update['camera']
    assert [recipe['camera'][k] for k in ('x','left','top','span')]==[-32,384,4,512]
    assert recipe['version']=='nex-wide-plan/1' and recipe['unet']==0
    assert recipe['frames']==N and recipe['fps']==20 and tuple(recipe['size'])==SIZE
    assert recipe['film']==stamp and recipe['source']==take['source'],'different square source'
    assert recipe['stage']['plate']==take['stages'][2]['image']
    before,after=recipe['programs'],update['programs']
    assert update==dict(recipe,journey=trip,programs=after),'different framing or treatment'
    assert before['renderer']==take['programs'] and after==dict(before,tools=after['tools'])
    assert trip['version']=='nex-journey/1'
    assert set(after['tools'])==set(before['tools'])|{'journey.nex','journey.py'}
    for name,digest in before['tools'].items():
        if name not in ('plano','panorama.py'):
            assert after['tools'][name]==digest,('different tool',name)
    assert take['version']=='nex-directed/1' and take['preview'] is False and take['rain'] is False
    assert take['eyelid'] and take['reflections'] and len(take['iris']['apertures'])==2
    assert set(take['volume']['maps'])==set(map(str,range(N)))
    plan=take['plan']
    assert (plan['frames'],plan['fps'],plan['samples'])==(N,20,N*2400)
    assert plan['beats']==[28,98,238] and plan['turns']==[17,-15,0] and plan['accent']==91
    assert [take['frames'][k]['signal'][4] for k in plan['beats']]==plan['turns']
    for doc in (control,variant):
        assert doc['version']=='nex-panorama/1' and doc['preview'] is False and doc['unet']==0
        assert len(doc['frames'])==N
        key=sha(json.dumps(doc['request'],sort_keys=True,separators=(',',':'),allow_nan=False).encode('ascii'))
        for k,(row,src) in enumerate(zip(doc['frames'],take['frames'],strict=True)):
            assert row['tick']==src['tick']==k and row['camera']==key,('changed camera or timing',k)
            assert row['input']==src['sha256'],('different square frame',k)
    assert trip['cuts']==blink_cuts(take)==[77,225],'cut missed closure'
    assert len(trip['scenes'])==2
    return trip


def plate(root,record,take,word):
    night,stamp=metadata(root)
    assert night['version']=='nex-night-assets/1' and stamp==record['source']
    assert record['place']==night['place']
    assert word in night['place'].lower() and night['parent']==take['parent']
    assert night['stages'][:2]==take['stages'][:2],'different actor or blink'
    path=root/'assets/scene'
    stage=night['stages'][2]
    assert stage['stage']=='scene' and stage['unet']==20
    doc=json.loads((path/'scene.json').read_bytes())
    assert stage['receipt']==file_sha(path/'scene.json') and doc['actor']==take['parent']
    assert doc['free'] is True and doc['unet']==20 and doc['sha256']==file_sha(path/'scene.f32')
    image=path/'scene.png'
    assert stage['image']==doc['png']==record['image']==file_sha(image)
    with Image.open(image,formats=['PNG']) as im:
        assert im.mode=='RGB' and im.size==(512,512)
        source=np.asarray(im,dtype='f')/255
    # Reconstruct from the original scene pixels. This window lies entirely
    # beyond the maximum coat extension x=480+112. There is no rain or scale.
    light=cv2.GaussianBlur(source**2.2,(0,0),2.35)
    t=np.clip((light.mean(2,keepdims=True)-.39)/.48,0,1)
    base=light*np.array([.12,.19,.30],dtype='f')
    linear=base+t*t*(3-2*t)*(light-base)*.72
    linear/=1+2.85*linear.mean(2,keepdims=True)
    return np.rint(linear[4:508,224:496]**(1/2.2)*255).astype(np.uint8)


def mae(u,v):
    return float(np.abs(np.subtract(u,v,dtype=np.int16)).mean())


class Transitions:
    def __init__(self,kind,plates,cuts):
        self.kind=kind
        self.plates=plates
        self.cuts=cuts
        self.distances=[]
        self.previous=None
        self.jumps=[]
        self.final=0.

    def sample(self,k,image,stage):
        observed=image[WINDOW]
        targets=(*self.plates,stage[WINDOW])
        distances=[mae(observed,target) for target in targets]
        self.distances.append(distances)
        wanted=int(k>=self.cuts[0])+int(k>=self.cuts[1])
        best=distances[wanted]
        assert best<5 and (self.kind!='png' or best==0),('wrong scene',self.kind,k,distances)
        assert all(v>=best+10 for j,v in enumerate(distances) if j!=wanted),('ambiguous cut',self.kind,k)
        if self.previous is not None:
            jump=mae(observed,self.previous)
            if jump>=10:
                self.jumps.append((k,jump))
        self.previous=observed.copy()
        if wanted==2:
            self.final=max(self.final,mae(image,stage))
            assert self.final<5 and (self.kind!='png' or self.final==0),('changed ending',self.kind,k)

    def summary(self):
        assert [k for k,_ in self.jumps]==self.cuts,('wrong visual cuts',self.kind,self.jumps)
        scores=np.sort(self.distances,axis=1)
        return dict(jumps=self.jumps,peak_plate_mae=float(scores[:,0].max()),
                    min_margin=float((scores[:,1]-scores[:,0]).min()),peak_ending_mae=self.final)


def audit(square,stage,journey,station,coast):
    (take,s),(a,h),(b,j)=[metadata(p) for p in (square,stage,journey)]
    trip=plans(take,s,a,b)
    cuts=trip['cuts']
    plates=[plate(p,record,take,word) for p,record,word in
            zip((station,coast),trip['scenes'],('platform','coast'),strict=True)]
    square_frames(square,take,N)
    wav(square,take,N,91)
    paths,sound=verify(stage,a,N)
    updated,track=verify(journey,b,N)
    assert sound==track==packets(square/'film.mp4',N,(512,512)) and len(sound[1])==658,'different AAC'
    png,video=(Transitions(kind,plates,cuts) for kind in ('png','h264'))
    before,after=hashlib.sha256(),hashlib.sha256()
    peak=face=0.
    with decode(stage) as p,decode(journey) as q:
        for k,(path,dest) in enumerate(zip(paths,updated,strict=True)):
            old,reference,e1=frame(path,a['frames'][k],before,p)
            new,encoded,e2=frame(dest,b['frames'][k],after,q)
            protect(picture(square,k),old,new,take['iris']['apertures'],take['frames'][k]['signal'][4],k)
            peak=max(peak,e1,e2)
            face=max(face,mae(reference[FACE],encoded[FACE]))
            png.sample(k,new,old)
            video.sample(k,encoded,old)
    assert before.hexdigest()==a['export']['rgb'] and after.hexdigest()==b['export']['rgb']
    assert [metadata(p)[1] for p in (square,stage,journey)]==[s,h,j],'changed manifest'
    return dict(frames=N,samples=N*2400,aac_packets=len(sound[1]),aac_packets_sha256=audio_hash(sound),
                square=s,control=h,journey=j,scenes=trip['scenes'],cuts=cuts,
                closure=[take['frames'][k]['controls'][8] for k in cuts],exact_final_frames=N-cuts[1],
                unchanged_faces=N,unchanged_eyes=2*N,max_frame_mae=peak,decoded_face_mae_peak=face,
                mp4=b['export']['mp4'],png=png.summary(),h264=video.summary())


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('square','stage','journey','station','coast'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.square,args.stage,args.journey,args.station,args.coast),
                     separators=(',',':'),allow_nan=False))
