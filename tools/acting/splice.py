"""Join two registered Cine takes on a moving gaze without repeating a frame."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile
import wave

import numpy as np
from PIL import Image

from panorama import View,Lens,digest,manifest,regular,require,vector
from wide_export import FFMPEG,SIZE,movie
from delivery import clock,listen,pictures

PROGRAM=Path(__file__).with_suffix('.nex')
ROOT=PROGRAM.parents[2]
VERSION='nex-splice/1'
HOP=2400
HANDLE=4


def choose(exe,rows,mode='run'):
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/'takes.json').write_text(json.dumps(rows,allow_nan=False))
        lines=subprocess.check_output([exe,mode,PROGRAM],cwd=tmp,timeout=45).splitlines()
    require(len(lines)==2,'missing solver output')
    decision,gains=vector(lines[0],4),vector(lines[1],257)
    i,j,count=map(int,decision[:3])
    require(np.isfinite(decision).all() and list(decision[:3])==[i,j,count]
            and np.isfinite(gains).all() and gains[0]==0 and gains[-1]==1 and (np.diff(gains)>0).all(),
            'invalid cut solver')
    require(count>0,'no matching open-eye turn, redirect one take')
    require(40<=i<=len(rows[0])-8 and 8<=j<=len(rows[1])-40,'invalid cut boundaries')
    return dict(cut=i,enter=j,frames=i+len(rows[1])-j,choices=count,cost=float(decision[3])),gains


def tracks(v):
    return np.column_stack((v.turns,v.poses[:,[0,1,8,2,3]])).tolist()


def pair(a,b):
    require(a.doc['parent']==b.doc['parent'] and a.eyes==b.eyes and
            all(a.doc['stages'][i][k]==b.doc['stages'][i][k]
                for i in (0,1) for k in ('receipt','image')),'different actor or pose')
    require(a.doc.get('matiz',{}).get('key')==b.doc.get('matiz',{}).get('key'),
            'different mouth key, direct both takes with the same neutral state')
    require(a.doc['stages'][2]['image']!=b.doc['stages'][2]['image'],'need distinct sets')
    require(a.doc['plan']['line']!=b.doc['plan']['line'],'need independent direction')
    require(a.doc['side']==b.doc['side'] and a.doc['rain']==b.doc['rain'],'different side or rain')
    # Each wide solver can trim up to 64 px on the outside. Keep both
    # backgrounds at their chosen focal length and take the smaller trim.
    x,y=a.camera['x'],b.camera['x']
    require((x<=0)==(y<=0),'different screen side')
    anchor=max(x,y) if x<=0 else min(x,y)
    rows=[tracks(a),tracks(b)]
    plan,gains=choose(a.exe,rows)
    i,j=plan['cut'],plan['enter']
    plan.update(anchors=[x,y],anchor=anchor,exit_pose=rows[0][i-1],entry_pose=rows[1][j],
                velocity=[rows[0][i-1][0]-rows[0][i-2][0],rows[1][j][0]-rows[0][i-1][0],
                          rows[1][j+1][0]-rows[1][j][0]])
    return plan,gains


def camera(view,anchor):
    from fiber import prepare as fiber
    from cloth import prepare as cloth
    from ambient import Ambient
    from bounce import Bounce
    from finish import Finish
    portrait=view.night/'assets/actor/subject.png'
    view.camera=dict(view.camera,x=anchor)
    view.fiber,_=fiber(view.exe,portrait,view.plate.alpha,view.eyes)
    view.cloth,_=cloth(view.exe,portrait,view)
    lens=Lens(view)
    view.ambient=Ambient(lens)
    view.ambient.bounce=Bounce(view)
    view.finish=Finish(view)
    return lens


def meter(lens,tick):
    from panorama import full
    v=lens.view
    pixels,_=lens.expose(tick)
    uv=full(v.model.project(v.turns[tick],v.motion[tick])[0])
    a,b=np.array(v.eyes)[:,:2]
    x,y=((uv-.5*(a+b))/(b[0]-a[0])).transpose(2,0,1)
    skin=((abs(x)<.51)&(y>-.72)&(y<-.24))|((abs(x)<.72)&(abs(x)>.28)&(y>.21)&(y<.56))
    yy,xx=np.nonzero(skin&(v.mask(tick)>.995))
    xx+=v.camera['x']
    require(len(xx)>=256 and xx.min()>=0 and xx.max()<SIZE[0] and yy.max()<SIZE[1],
            'face not visible for light metering')
    return np.median(lens.linear[pixels[yy,xx]],axis=0).tolist()


def exposure(exe,medians,mode='run'):
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/'light.json').write_text(json.dumps(medians,allow_nan=False))
        raw=subprocess.check_output([exe,mode,PROGRAM.with_name('meter.nex')],cwd=tmp,timeout=30)
    gains=np.stack([vector(row,6) for row in raw.splitlines()])
    require(gains.shape==(11,6) and np.all((gains>=.64)&(gains<=1.56)) and
            (gains[-1]==1).all() and np.max(np.abs(gains[:,:3]*gains[:,3:]-1))<1e-12,
            'invalid light adaptation')
    return gains


class Adapt:
    """Expose the premultiplied actor before the wide composite, never mix two faces."""
    def __init__(self,ambient,tick,ramp):
        self.ambient,self.tick,self.ramp=ambient,tick,ramp.astype('f')
        self.bounce=ambient.bounce

    def illuminate(self,v,k,actor,alpha,weather,base):
        from panorama import rgb8
        linear,encoded=self.ambient.illuminate(v,k,actor,alpha,weather,base)
        distance=abs(self.tick-k)
        if distance>=len(self.ramp)-1:
            return linear,encoded
        transmitted=v.plate.background*(1-alpha[...,None])+weather
        surface=np.maximum(0,linear-transmitted)
        # Guard rain, weakly covered edges and the primary glint.
        peak=linear.max(2,keepdims=True)
        keep=np.minimum(1,4*alpha[...,None])*np.clip((1-peak)/.22,0,1)
        change=surface*keep*(self.ramp[distance]-1)
        # Reserve headroom for glints even at the upper gain bound.
        adjusted=np.maximum(0,linear+np.minimum(change,.9*(1-linear)))
        return adjusted,rgb8(adjusted**(1/2.2))


def balance(lenses,plan):
    ticks=(plan['cut']-1,plan['enter'])
    levels=[meter(l,k) for l,k in zip(lenses,ticks,strict=True)]
    gains=exposure(lenses[0].view.exe,levels)
    for i,(lens,k) in enumerate(zip(lenses,ticks,strict=True)):
        v=lens.view
        v.ambient=Adapt(v.ambient,k,gains[:,3*i:3*i+3])
    return dict(linear_rgb=levels,gain=gains[0].tolist(),ticks=10)


def mix(a,b,plan,gains,target):
    def read(v):
        path=regular(v.take/'resonance.wav',v.doc['audio']['stems']['resonance'])
        with wave.open(str(path),'rb') as f:
            require(f.getparams()[:4]==(2,2,48000,v.n*HOP),'invalid stereo mix')
            return np.frombuffer(f.readframes(v.n*HOP),dtype='<i2').reshape(v.n*HOP,2)
    x,y=read(a),read(b)
    i,j,h=HOP*plan['cut'],HOP*plan['enter'],HANDLE*HOP
    t=np.interp(np.linspace(0,256,2*h),np.arange(257),gains)[:,None]
    overlap=np.rint((1-t)*x[i-h:i+h]+t*y[j-h:j+h]).astype('<i2')
    pcm=np.concatenate([x[:i-h],overlap,y[j+h:]])
    require(len(pcm)==plan['frames']*HOP,'audio sync')
    with wave.open(str(target),'wb') as f:
        f.setparams((2,2,48000,len(pcm),'NONE',''))
        f.writeframes(pcm.astype('<i2').tobytes())


def source(plan,k):
    return (0,k) if k<plan['cut'] else (1,plan['enter']+k-plan['cut'])


def keys(plan):
    i=plan['cut']
    return [0,i-3,i-2,i-1,i,i+1,i+2,plan['frames']-1]


def signature(exe):
    sig=runpy.run_path(str(ROOT/'plano'))['signature'](exe,ambient=True,finish=True,bounce=True)
    files=[PROGRAM,PROGRAM.with_name("meter.nex"),Path(__file__),PROGRAM.with_name('delivery.py'),ROOT/'enlace']
    return dict(camera=sig,edit={p.name:digest(p) for p in files})


def recheck(v):
    regular(v.night/'result.json',v.source)
    regular(v.take/'result.json',v.movie)
    for k,name in enumerate(('actor/subject.png','pose/closed.png','scene/scene.png')):
        regular(v.night/'assets'/name,v.doc['stages'][k]['image'])
    regular(v.take/'resonance.wav',v.doc['audio']['stems']['resonance'])


def export(folder,stage,n):
    target=stage/'film.mp4'
    subprocess.run([*FFMPEG,'-n','-framerate','20','-start_number','0','-threads','1',
                    '-i',folder/'frame_%03d.png','-i',stage/'mix.wav','-map','0:v:0','-map','1:a:0',
                    '-c:v','libx264','-pix_fmt','yuv420p','-crf','15','-preset','fast',
                    '-threads','3','-c:a','aac','-b:a','224k','-movflags','+faststart',target],
                   check=True,timeout=300)
    stable,count,_=clock(target,n)
    sound=listen(stage,n)
    raw=hashlib.sha256()
    worst=0.
    cmd=[*FFMPEG,*movie(target),'-map','0:v:0','-fps_mode','passthrough','-pix_fmt','rgb24',
         '-threads','1','-f','rawvideo','-']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as pipe:
        try:
            for k in range(n):
                with Image.open(folder/f'frame_{k:03d}.png',formats=['PNG']) as image:
                    require(image.size==SIZE and image.mode=='RGB','invalid wide picture')
                    data=image.tobytes()
                raw.update(data)
                decoded=pipe.stdout.read(len(data))
                require(len(decoded)==len(data),'missing decoded frame')
                err=np.subtract(np.frombuffer(decoded,np.uint8),np.frombuffer(data,np.uint8),dtype=np.int16)
                mae=float(np.abs(err).mean())
                require(mae<5,f'decoded frame {k} MAE {mae}')
                worst=max(worst,mae)
            require(not pipe.stdout.read(1) and pipe.wait(timeout=30)==0,'extra decoded frames')
        finally:
            if pipe.poll() is None:
                pipe.kill()
    return dict(aac=stable,packets=count,audio_relative_error=sound,frames=n,samples=n*HOP,
                rgb=raw.hexdigest(),max_frame_mae=worst,last_frame_mae=mae)


def brief(plan):
    return {k:plan[k] for k in ('cut','enter','frames')}



def check(exe,folder,stamp):
    """Verify a portable movie against its receipt, without source paths or weights."""
    receipt=regular(folder/'result.json',stamp)
    require(receipt.stat().st_size<=512*1024,'oversized receipt')
    d=manifest(receipt)
    require(d['version']==VERSION and d['preview'] is False and d['unet']==0,'not a complete splice')
    charts=d['tracks']
    require(len(charts)==2 and all(len(track) in (160,280) and all(len(row)==6 and
            all(type(x) in (int,float) and abs(x)<=30 for x in row) for row in track)
            for track in charts),'invalid performance rows')
    plan=d['plan']
    for p in (PROGRAM,PROGRAM.with_name('meter.nex')):
        require(d['programs']['edit'][p.name]==digest(p),'different NEX program')
    selected,_=choose(exe,charts)
    for key,val in selected.items():
        require((abs(plan[key]-val)<1e-9 if key=='cost' else plan[key]==val),'different motion decision')
    i,j,n=selected['cut'],selected['enter'],selected['frames']
    require(plan['exit_pose']==charts[0][i-1] and plan['entry_pose']==charts[1][j],
            'invalid boundary poses')
    require(len(d['sources'])==2 and [s['frames'] for s in d['sources']]==list(map(len,charts))
            and all(s['wide']['x']==plan['anchor'] for s in d['sources'])
            and d['sources'][0]['scene']!=d['sources'][1]['scene'],'invalid camera pair')
    ticks=keys(selected)
    seq=d['sequence']
    require(d['photos']==ticks and len(seq)==n and all(row[:3]==[k,*source(selected,k)] and
            len(row)==5 for k,row in enumerate(seq)),'invalid sequence')
    files={'film.mp4','mix.wav'}|{f'{k}.png' for k in ticks}
    require(files==set(d['files']) and {p.name for p in folder.iterdir()}==files|{'result.json'},
            'unexpected files')
    for name in files:
        regular(folder/name,d['files'][name])
    require(all(d['files'][f'{k}.png']==seq[k][-1] for k in ticks),'different stills')
    report=d['export']
    require(report['frames']==n and report['samples']==n*HOP
            and 0<=report['last_frame_mae']<=report['max_frame_mae']<5
            and clock(folder/'film.mp4',n)[:2]==(report['aac'],report['packets']),
            'invalid movie or audio clock')
    listen(folder,n)
    pictures(folder,ticks)
    return dict(brief(selected),unet=0)


def run(exe,paths,out,preview):
    origin=signature(exe)
    views=[View(exe,p,t,[0,0,0]) for p,t in (paths[:2],paths[2:])]
    plan,gains=pair(*views)
    result=brief(plan)
    if out is None:
        return dict(result,choices=plan['choices'],unet=0)
    require(out.parent.is_dir() and not out.exists() and
            not any(out.is_relative_to(p) or p.is_relative_to(out) for p in paths),'need a separate new output')
    lenses=[camera(v,plan['anchor']) for v in views]
    light=balance(lenses,plan)
    ticks=keys(plan)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        stage=Path(work)/'delivery'
        folder=Path(work)/'frames'
        stage.mkdir()
        folder.mkdir()
        proof=[]
        for k in (ticks if preview else range(plan['frames'])):
            s,u=source(plan,k)
            frame,_=lenses[s].expose(u)
            file=folder/f'frame_{k:03d}.png'
            Image.fromarray(frame).save(file,compress_level=2)
            proof.append([k,s,u,views[s].records[u]['sha256'],digest(file)])
            if k in ticks:
                shutil.copyfile(file,stage/f'{k}.png')
        report=None
        if not preview:
            mix(*views,plan,gains,stage/'mix.wav')
            report=export(folder,stage,plan['frames'])
            pictures(stage,ticks)
        for v in views:
            recheck(v)
        require(origin==signature(exe),'program changed while editing')
        files={p.name:digest(p) for p in stage.iterdir()}
        doc=dict(version=VERSION,plan=plan,light=light,tracks=[tracks(v) for v in views],actor=views[0].doc['stages'][0]['image'],
                 programs=origin,sources=[dict(night=v.source,take=v.movie,
                 scene=v.doc['stages'][2]['image'],frames=v.n,wide=v.camera,
                 bounce=v.ambient.bounce.info) for v in views],
                 preview=preview,unet=0,photos=ticks,files=files,sequence=proof,export=report)
        with (stage/'result.json').open('x') as f:
            print(json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False),file=f)
        runpy.run_path(str(ROOT/'entrega'))['publish'](stage,out)
    return dict(result,unet=0,preview=True) if preview else dict(result,unet=0)
