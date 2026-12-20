"""Check the 280-frame jazz shot against its original wide control and source.

Protocol fixed on control #241 before the stage render, 2026-12-20.
The face in x[110:337], y[110:297] matches the square at x+32 exactly in
all 280 control PNGs. Require every pixel of that crop and both moving eye
patches to stay exact in the new PNGs. Report H.264 compression separately.

The piano's wood strips are x[535:635] y[235:249], x[520:614] y[273:294],
x[660:777] y[257:299]. In the control these have red levels near 54, 33,
26 at both 000 and 091. A new fixed warm light can change their baseline.
For all 127 ticks where signal[2] is zero, compare each strip to its own
frame 000. Require identical pixels in PNG and mean red drift <=3 in H.264.
In at least one common strip in both formats require mean red gain >=5,
red minus blue gain >=2 at signal[2]>=.9 and Pearson correlation >=.80
between the red response and signal[2] over all 280 ticks.

The top wood edge under the lid in x[545:610] y[213:247] is near y=232
in the control, with about 49 codes of red contrast. Require contrast >=25
and drift <=4 pixels in both formats. Check changes on the wall and floor
separately. These measurements apply to this fixed camera and performance.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from acting_movie import frames as square_frames,picture,wav
from acting_platform_movie import decode,frame,metadata,sha,verify
from wide_export import SIZE,audio_hash,packets

N=280
FACE=np.s_[110:297,110:337]
WOOD=(np.s_[235:249,535:635],np.s_[273:294,520:614],np.s_[257:299,660:777])
WALL=np.s_[12:58,522:839]
FLOOR=np.s_[467:497,535:845]


def plans(take,stamp,old,new):
    recipe=old['request']
    update=new['request']
    assert recipe.get('stage') is None and isinstance(update.get('stage'),dict),'expected control then stage'
    assert old['camera']==new['camera']==recipe['camera']==update['camera'],'different camera'
    assert recipe['camera']['x']==-32 and recipe['frames']==N and recipe['fps']==20
    assert recipe['version']=='nex-wide-plan/1' and recipe['unet']==0 and tuple(recipe['size'])==SIZE
    assert recipe['film']==stamp and recipe['source']==take['source'],'different square source'
    before,after=recipe['programs'],update['programs']
    assert update==dict(recipe,stage=update['stage'],programs=after),'different inputs or treatments'
    assert before['renderer']==take['programs'] and after==dict(before,tools=after['tools'])
    for name,digest in before['tools'].items():
        if name not in ('plano','panorama.py'):
            assert after['tools'][name]==digest,('different tool',name)
    assert take['version']=='nex-directed/1' and take['preview'] is False
    assert take['eyelid'] and take['reflections'] and len(take['iris']['apertures'])==2
    assert set(take['volume']['maps'])==set(map(str,range(N)))
    plan=take['plan']
    assert (plan['frames'],plan['fps'],plan['samples'])==(N,20,N*2400)
    assert plan['beats']==[28,98,238] and plan['turns']==[17,-15,0] and plan['accent']==91
    assert len(take['frames'])==N
    assert [take['frames'][k]['signal'][4] for k in plan['beats']]==plan['turns']
    for doc in (old,new):
        assert doc['version']=='nex-panorama/1' and doc['preview'] is False and doc['unet']==0
        assert len(doc['frames'])==N
        key=sha(json.dumps(doc['request'],sort_keys=True,separators=(',',':'),allow_nan=False).encode('ascii'))
        for k,(row,src) in enumerate(zip(doc['frames'],take['frames'],strict=True)):
            assert row['tick']==src['tick']==k and row['camera']==key,('changed camera or timing',k)
            assert row['input']==src['sha256'],('different square frame',k)
    light=np.array([row['signal'][2] for row in take['frames']])
    assert light.min()==light[0]==0 and light.max()==light[91]==1 and (light==0).sum()==127
    return light


def protect(path,old,new,eyes,yaw,k):
    with Image.open(path,formats=['PNG']) as image:
        assert image.mode=='RGB' and image.size==(512,512)
        source=np.asarray(image)[:504,32:]
    assert np.array_equal(old[FACE],source[FACE]) and np.array_equal(new[FACE],source[FACE]),('changed face',k)
    # The plate has its own vertical crop. The foreground maps at y+0.
    shift=round((eyes[1][0]-eyes[0][0])*np.sin(np.deg2rad(yaw)))-32
    for cx,cy,r,h,_ in eyes:
        x,y=round(cx)+shift,round(cy)
        rx,ry=round(1.25*r),round(1.7*h)
        box=np.s_[y-ry:y+ry,x-rx:x+rx]
        assert 0<x-rx<x+rx<480 and 0<y-ry<y+ry<504
        assert np.array_equal(new[box],source[box]),('changed eye',k,x,y)


def edge(rgb):
    # Vertical first half-contrast crossing between lid and wood.
    profile=rgb[213:247,545:610,0].mean(axis=1)
    dark,bright=profile[:12].mean(),profile[-8:].mean()
    return 213+int(np.argmax(profile>=(dark+bright)/2)),float(bright-dark)


class Response:
    def __init__(self,label,light):
        self.label=label
        self.light=light
        self.strips=[]
        self.scene=[]
        self.border=[]
        self.off_peak=0.

    def sample(self,k,old,new):
        strips=[new[box] for box in WOOD]
        if k==0:
            self.baseline=[patch.copy() for patch in strips]
        self.strips.append([patch.mean(axis=(0,1)) for patch in strips])
        if self.light[k]==0:
            for i,(orig,now) in enumerate(zip(self.baseline,strips,strict=True)):
                if self.label=='png':
                    assert np.array_equal(orig,now),('wood moved while off',k,i)
                drift=abs(float(now[...,0].mean()-orig[...,0].mean()))
                assert drift<=3,('red drift while off',self.label,k,i,drift)
                self.off_peak=max(drift,self.off_peak)
        base,_=edge(old)
        position,contrast=edge(new)
        assert abs(position-base)<=4 and contrast>=25,('unstable lid',self.label,k,position,base,contrast)
        self.border.append((position,contrast))
        self.scene.append([np.abs(np.subtract(new[box],old[box],dtype=np.int16)).mean()
                           for box in (WALL,FLOOR,FACE)])

    def summary(self):
        traces=np.asarray(self.strips)
        delta=traces-traces[0]
        gains=delta[self.light>=.9].mean(axis=0)
        tracks=[]
        for gain,trace in zip(gains,delta[:,:,0].T,strict=True):
            corr=float(np.corrcoef(trace,self.light)[0,1]) if np.ptp(trace)>0 else 0.
            tracks.append(dict(gain_rgb=gain.tolist(),correlation=corr,
                               lit=bool(gain[0]>=5 and gain[0]-gain[2]>=2 and corr>=.80)))
        assert any(t['lit'] for t in tracks),('no warm wood response',self.label,tracks)
        scene=np.asarray(self.scene)
        assert scene[:,:2].min()>0,('unchanged wall or floor',self.label)
        return dict(wood=tracks,max_red_drift_off=self.off_peak,
                    lid_y=[min(y for y,c in self.border),max(y for y,c in self.border)],
                    min_lid_contrast=min(c for y,c in self.border),
                    min_wall_mae=float(scene[:,0].min()),min_floor_mae=float(scene[:,1].min()),
                    max_face_mae=float(scene[:,2].max()))


def audit(square,control,stage):
    (take,s),(a,h),(b,j)=[metadata(p) for p in (square,control,stage)]
    light=plans(take,s,a,b)
    square_frames(square,take,N)
    wav(square,take,N,91)
    paths,sound=verify(control,a,N)
    updated,track=verify(stage,b,N)
    assert sound==track==packets(square/'film.mp4',N,(512,512)) and len(sound[1])==658,'different AAC'
    png,video=Response('png',light),Response('h264',light)
    before,after=hashlib.sha256(),hashlib.sha256()
    peak=0.
    with decode(control) as p,decode(stage) as q:
        for k,(path,dest) in enumerate(zip(paths,updated,strict=True)):
            old,original,e1=frame(path,a['frames'][k],before,p)
            new,encoded,e2=frame(dest,b['frames'][k],after,q)
            peak=max(peak,e1,e2)
            protect(picture(square,k),old,new,take['iris']['apertures'],take['frames'][k]['signal'][4],k)
            png.sample(k,old,new)
            video.sample(k,original,encoded)
    assert before.hexdigest()==a['export']['rgb'] and after.hexdigest()==b['export']['rgb']
    assert [metadata(p)[1] for p in (square,control,stage)]==[s,h,j],'changed manifest'
    one,two=png.summary(),video.summary()
    assert any(u['lit'] and v['lit'] for u,v in zip(one['wood'],two['wood'],strict=True)), \
        'no common strip survived H.264'
    return dict(frames=N,samples=N*2400,aac_packets=len(sound[1]),aac_packets_sha256=audio_hash(sound),
                square=s,control=h,stage=j,max_frame_mae=peak,unchanged_faces=N,unchanged_eyes=2*N,
                yaw=take['plan']['turns'],off_ticks=int((light==0).sum()),peak_tick=int(light.argmax()),
                mp4=b['export']['mp4'],png=one,h264=two)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('square','control','stage'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.square,args.control,args.stage),separators=(',',':'),allow_nan=False))
