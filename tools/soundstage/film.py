"""A brief, editable portrait job. Plans by default. Render only on an explicit host."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import wave

from PIL import Image

from direction import STAGE, NEURAL, compile_job, content, packed, program
from camera import render
from depth_keys import publish, rss
from portrait_cast import anchor, manifest
from recast import scene
from render import WEIGHTS,digest
from worker import require


def run(nex,args,cwd=None):
    return subprocess.check_output([str(nex.resolve()),*map(str,args)],cwd=cwd,
                                   env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=240)


def sources():
    files=['camera.py','direction.py','film.py','rain.nex','sound.nex','direct.nex']
    files+=['../neural/'+x for x in ('nocturne.py','nocturne.nex','nocturne_take.py',
             'portrait_take.py','weather.py','breeze.nex','attention.nex','attention.py',
             'portraits/sol-style.json','portraits/sol-rig.json','portraits/sol-lids.json',
             'portraits/sol-1721.json','recast.py','portrait_cast.py','sd15_mlx.py','sd15_torch.py')]
    return {name:digest(STAGE/name) for name in files}


def asset_ids(folder,v,nex):
    z,actor,job,_=anchor(folder/'actor')
    require(job==manifest(NEURAL/'portraits/sol-1721.json'),'different actor')
    pose=manifest(folder/'pose/pose.json')
    require(pose['job']==manifest(NEURAL/'portraits/sol-lids.json') and pose['weights']==WEIGHTS
            and pose['keys_sha256']==actor and pose['sha256']==digest(folder/'pose/closed.f32'),
            'different eyelids')
    require(manifest(folder/'scene/scene.json')['spec']==v['scene'],'different scene')
    scene(folder/'scene',nex,actor,z)
    ids = dict(actor=actor,pose=digest(folder/'pose/pose.json'),scene=digest(folder/'scene/scene.json'))
    if v['opening']:
        _,key,opening,_=anchor(folder/'platform')
        require(opening==v['opening'],'different opening')
        ids['opening']=key
    return ids


def generate(a,v):
    folder=a.out/'assets'
    folder.mkdir()
    def stage(name,script,*args):
        cmd=[sys.executable,'-B',NEURAL/script,'--backend',a.backend,'--weights',a.weights,
             '--nex',a.nex,'--out',folder/name,*args]
        subprocess.run(list(map(str,cmd)),check=True)
    portrait=NEURAL/'portraits'
    stage('actor','portrait_cast.py','--job',portrait/'sol-1721.json')
    stage('pose','portrait_cast.py','--job',portrait/'sol-lids.json','--actor',folder/'actor')
    publish(folder/'scene-spec.json',v['scene'])
    stage('scene','recast.py','--spec',folder/'scene-spec.json','--actor',folder/'actor')
    if v['opening']:
        stage('platform','portrait_cast.py','--job',STAGE/'platform.json')
    return folder


def picture_id(job,src):
    # A change to the rain affects the image. Instrumentation and individual
    # notes do not. Avoid invalidating images when only sound.nex changes.
    return content([job['picture'],job['sound']['rain'],WEIGHTS,
                    {k:v for k,v in src.items() if k!='sound.nex'}])


def reuse(folder,picture,n):
    doc=manifest(folder/'result.json')
    require(doc['version']=='nex-soundstage/1' and doc['mode']=='film'
            and doc['picture_id']==picture and len(doc['images'])==n,'different picture or incomplete film')
    for k,row in enumerate(doc['images']):
        path=folder/f'frame_{k:03d}.png'
        require(row['tick']==k and not path.is_symlink() and digest(path)==row['sha256'],'altered frame')
        with Image.open(path) as im:
            require(im.size==(512,512) and im.mode=='RGB' and im.format=='PNG','image contract')
            im.verify()
    return doc


def sound(a,cue):
    publish(a.out/'cue.json',cue)
    result=run(a.nex,['run',STAGE/'sound.nex'],a.out).splitlines()
    stems={}
    for name in ('resonance','air','music','accent'):
        path=a.out/(name+'.wav')
        with wave.open(str(path),'rb') as w:
            require((w.getnframes(),w.getnchannels(),w.getsampwidth(),w.getframerate())==
                    (cue['frames']*2400,2,2,48000),'invalid PCM')
        stems[name]=digest(path)
    return dict(lufs=float(result[0]),seconds=float(result[1]),stems=stems,
                accent_sample=cue['accent']*2400)


def encode_mp4(folder, audio, output, *, portable):
    # Encode from the original PNGs, without a second MJPEG generation.
    # Some scalar YUV420 -> RGB paths truncate darker than SIMD. Center
    # the error between decoders by one limited-range code. Leave black,
    # peak white and both chroma planes unchanged before compression.
    filters = (['-vf', "format=yuv420p,lutyuv=y='if(between(val,17,233),val+1,val)'"]
               if portable else [])
    subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-framerate','20','-i','frame_%03d.png',
                    '-i',audio,'-map','0:v','-map','1:a',*filters,'-c:v','libx264','-pix_fmt',
                    'yuv420p','-crf','14','-preset','medium','-threads','3','-c:a','aac','-b:a',
                    '256k','-movflags','+faststart',output],cwd=folder,check=True,timeout=300)


def write_movie(a,n,*,portable=False):
    run(a.nex,['movie','.',20,n,'film.avi'],a.out)
    exports={'film.avi':digest(a.out/'film.avi')}
    if a.mp4:
        encode_mp4(a.out,'resonance.wav','film.mp4',portable=portable)
        exports['film.mp4']=digest(a.out/'film.mp4')
    return exports


def execute(a):
    start=time.monotonic()
    require(__debug__,'enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    src=sources()
    binary=digest(a.nex)
    require(bool(a.line)!=bool(a.job),'one direction or expanded job required')
    job=program(a.nex,a.line) if a.line else manifest(a.job)
    rows,signals,cue=compile_job(a.nex,job)
    v=job['picture']
    n=cue['frames']
    picture=picture_id(job,src)
    require(not a.reuse or (not a.assets and a.mode=='film'),'reuse is for complete films')
    require(a.mode!='sound' or not a.assets,'sound does not use assets')
    require(not a.mp4 or a.mode=='film','MP4 requires film')
    require(not a.render or (a.out and not a.out.exists() and not a.out.is_symlink()),'fresh output needed')
    require(a.tick is None or (a.mode=='photo' and 0<=a.tick<n),'tick is for one still')
    poster=cue['accent'] if a.tick is None else a.tick
    old=reuse(a.reuse,picture,n) if a.reuse else None
    ids=asset_ids(a.assets,v,a.nex) if a.assets else None
    if old:
        ids=old['assets']
    fresh=a.mode!='sound' and not old
    if a.render and fresh:
        require(a.backend and a.weights,'specify backend and existing verified assets')
    if a.mp4 and a.render:
        require(shutil.which('ffmpeg'),'ffmpeg unavailable')
    steps=0
    if fresh and not ids:
        steps=manifest(NEURAL/'portraits/sol-1721.json')['steps']+manifest(
              NEURAL/'portraits/sol-lids.json')['closed']['steps']+v['scene']['job']['steps']
        if v['opening']:
            steps+=v['opening']['steps']
    plan=dict(mode=a.mode,fps=20,frames=n if a.mode=='film' else int(a.mode=='photo'),
              audio_samples=0 if a.mode=='photo' else n*2400,unet_steps=steps,
              decode_frames=(n if a.mode=='film' else 1) if fresh else 0,
              poster=None if a.mode=='sound' else poster,render=a.render)
    print(packed(plan),flush=True)
    if a.expand:
        require(not a.expand.exists() and not a.expand.is_symlink(),'choose a fresh export')
        require(not a.render or a.out.resolve() not in (a.expand.resolve(),*a.expand.resolve().parents),
                'export outside render directory')
        publish(a.expand,job)
    if not a.render:
        return
    a.out.mkdir(parents=True,exist_ok=False)
    publish(a.out/'job.json',job)
    publish(a.out/'plan.json',plan)
    images=[]
    if old:
        for row in old['images']:
            name=f"frame_{row['tick']:03d}.png"
            shutil.copyfile(a.reuse/name,a.out/name)
            require(digest(a.out/name)==row['sha256'],'changed during reuse')
        images=old['images']
    elif fresh:
        if not a.assets:
            a.assets=generate(a,v)
            ids=asset_ids(a.assets,v,a.nex)
        ticks=[poster] if a.mode=='photo' else range(n)
        for k,pixels,step in render(a,job,rows,signals,ticks):
            file=a.out/f'frame_{k:03d}.png'
            Image.fromarray(pixels).save(file,compress_level=2)
            images.append(dict(tick=k,sha256=digest(file),min_step=step))
        require(ids==asset_ids(a.assets,v,a.nex),'changed asset')
    if images:
        shutil.copyfile(a.out/f'frame_{poster:03d}.png',a.out/'poster.png')
    audio=None if a.mode=='photo' else sound(a,cue)
    exports=write_movie(a,n) if a.mode=='film' else {}
    require(src==sources() and binary==digest(a.nex),'render sources changed')
    result=dict(version='nex-soundstage/1',mode=a.mode,plan=plan,nex=binary,source=src,
                backend=old['backend'] if old else a.backend if fresh else None,assets=ids,
                reused=digest(a.reuse/'result.json') if old else None,picture_id=picture,
                job_sha256=digest(a.out/'job.json'),images=images,sound=audio,exports=exports,
                host_rss_bytes=rss(),elapsed_s=time.monotonic()-start)
    publish(a.out/'result.json',result)
    print(packed(dict(seconds=result['elapsed_s'],result=digest(a.out/'result.json'))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('line',nargs='?')
    p.add_argument('--nex',required=True,type=Path)
    for key in ('assets','reuse','job','weights','expand','out'):
        p.add_argument('--'+key,type=Path)
    p.add_argument('--mode',choices=('film','sound','photo'),default='film')
    p.add_argument('--tick',type=int)
    p.add_argument('--backend',choices=('cpu','metal','cuda'))
    p.add_argument('--mp4',action='store_true')
    p.add_argument('--render',action='store_true')
    try:
        execute(p.parse_args())
    except (ValueError,FileNotFoundError,KeyError,TypeError) as exc:
        p.error(str(exc))
