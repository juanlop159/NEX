"""Plan or render a two-person sequence. No implicit downloads. Separate model and replay budgets."""
import argparse
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import time

import numpy as np
from PIL import Image

from wide import CAST, HERE, DEFAULT, versions
from assets import verified_plate, paths
from director import compile_score, program, packed
from expose import Frame
from camera import shower
from depth_keys import publish, rss, seal
from direction import content
from film import sound, write_movie
from portrait_cast import manifest
from portrait_take import decoder
from render import digest
from worker import require


def sources():
    return dict(versions(), **{file.name:digest(file) for file in HERE.iterdir()
                               if file.suffix in ('.py','.nex')})


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('line',nargs='?')
    for name in ('nex','cast','job','cache','export','out','weights'):
        p.add_argument('--'+name,type=Path,required=name=='nex')
    for name in ('render','replay','mp4','resume'):
        p.add_argument('--'+name,action='store_true')
    p.add_argument('--preview',nargs='+',type=int)
    p.add_argument('--mode',choices=('clean','neural','still'),default='clean')
    p.add_argument('--backend',choices=('metal','cpu','cuda'))
    p.add_argument('--pause-after',type=int,help='stop after N new frames and save a resume point')
    a=p.parse_args(argv)
    require(bool(a.line)!=bool(a.job),'one direction or one editable job')
    require(not a.preview or (not a.mp4 and min(a.preview)>=0 and max(a.preview)<280),'preview or movie')
    require(not a.resume or a.render,'resume requires rendering')
    require(a.pause_after is None or a.render and a.pause_after>0,'pause range')
    require(not a.export or (not a.export.exists() and not a.export.is_symlink()),'fresh export needed')
    return a


def score(a):
    cast=manifest(a.cast) if a.cast else DEFAULT
    job=program(a.nex,a.line,cast) if a.line else manifest(a.job)
    specs,cam,one,two,cue=compile_score(a.nex,job,cast)
    return job,specs,cam,(None,one,two),cue


def shot_frame(a,k,clock,models,rain,decode):
    _,_,cam,rows,_=clock
    role=int(cam[k,1])
    row=rows[role][k] if role else None
    data,minimum,error=models[role].perform(cam[k],row,a.mode,decode,rain[k] if rain is not None else None)
    file=a.out/f'frame_{k:03d}.png'
    require(not file.is_symlink(),'linked frame')
    # Only an interrupted, uncommitted next frame can be replaced on resume.
    import io
    raw=io.BytesIO()
    Image.fromarray(data).save(raw,format='PNG',compress_level=2)
    seal(file,raw.getvalue())
    return dict(tick=k,role=role,sha256=digest(file),minimum=minimum,residual=error)


def checkpoint(a,identity,ticks):
    path=a.out/'progress.json'
    if a.resume:
        require(a.out.is_dir() and not a.out.is_symlink() and not (a.out/'result.json').exists(),
                'unfinished folder required')
        progress=manifest(path)
        require(progress['identity']==identity,'changed resume request')
        done=progress['frames']
        require(len(done)<=len(ticks) and [f['tick'] for f in done]==ticks[:len(done)],'resume order')
        for f in done:
            p=a.out/('frame_%03d.png'%f['tick'])
            require(not p.is_symlink() and f['sha256']==digest(p),'changed frame')
        return progress
    a.out.mkdir(parents=True,exist_ok=False)
    progress=dict(identity=identity,frames=[],runs=[])
    publish(path,progress)
    return progress


def finish(a,cue):
    # Work off hard links so interruption during encoding leaves no partial
    # soundtrack or broken movie at its final name. Never replace other media.
    with tempfile.TemporaryDirectory(dir=a.out) as folder:
        temp=Path(folder)
        for k in range(280):
            name=f'frame_{k:03d}.png'
            os.link(a.out/name,temp/name)
        run=SimpleNamespace(out=temp,nex=a.nex,mp4=a.mp4)
        output=dict(audio=sound(run,cue),exports=write_movie(run,280))
        for src in temp.iterdir():
            if src.suffix not in ('.avi','.wav','.json','.mp4'):
                continue
            dst=a.out/src.name
            if dst.exists():
                require(not dst.is_symlink() and digest(dst)==digest(src),'unexpected existing media')
            else:
                os.link(src,dst)
        return output


def run(a):
    os.environ['NEX_NO_UPDATE']='1'
    start=time.monotonic()
    require(__debug__,'enable assertions')
    clock=score(a)
    job,specs,cam,rows,cue=clock
    ticks=sorted(set(a.preview)) if a.preview else list(range(280))
    limit=60+sum(s['role']['attempts']*33+18 for s in specs[1:])+8*(a.mode=='neural')
    plan=dict(version='nex-encounter/1',frames=len(ticks),fps=20,size=[704,396],shots=len(job['cut'])-1,
              audio_samples=0 if a.preview else 672000,max_unet=0 if a.replay else limit,render=a.render)
    print(packed(plan),flush=True)
    if a.export:
        publish(a.export,job)
    if not a.render:
        return
    require(a.cache and a.weights and a.backend and a.out,'cache, weights, backend and out required')
    require(not a.cache.is_symlink() and not a.out.is_symlink() and
            a.out.resolve()!=a.cache.resolve() and a.out.resolve() not in a.cache.resolve().parents
            and a.cache.resolve() not in a.out.resolve().parents,'independent cache and output')
    require(a.resume==a.out.exists(),'new output needed or use --resume')
    require(not a.mp4 or shutil.which('ffmpeg'),'ffmpeg missing')
    require(not a.resume or a.replay,'resume needs --replay to prohibit model resampling')
    a.steps=0
    src=sources()
    nex=digest(a.nex)
    if a.replay:
        require(all(paths(a.cache,s)[0].is_dir() for s in specs),'missing replay plates')
    items=[verified_plate(a,spec) for spec in specs]
    identity=dict(job=job,inputs=[content(meta) for meta,_ in items],sources=src,
                  nex=nex,backend=a.backend,mode=a.mode,mp4=a.mp4,preview=ticks if a.preview else None)
    progress=checkpoint(a,identity,ticks)
    resumed=len(progress['frames'])
    progress['runs'].append(dict(first=resumed,unet=a.steps))
    rain=shower(a.nex,280,.46) if job['rain'] else None
    prepare,decode=decoder(a.weights/'taesd_decoder.safetensors',a.backend)
    models={i:Frame(meta,states,prepare) for i,(meta,states) in enumerate(items)
            if i in set(cam[ticks,1])}
    for k in ticks[resumed:]:
        progress['frames'].append(shot_frame(a,k,clock,models,rain,decode))
        count=len(progress['frames'])
        progress['runs'][-1].update(count=count-resumed,seconds=time.monotonic()-start,rss_bytes=rss())
        publish(a.out/'progress.json',progress)
        if count%40==0:
            print(count,round(time.monotonic()-start,1),flush=True)
        if count-resumed==a.pause_after and count<len(ticks):
            print('paused',count,flush=True)
            return
    output={}
    if not a.preview:
        output=finish(a,cue)
    require(sources()==src and digest(a.nex)==nex,'code changed while shooting')
    progress['runs'][-1].update(count=len(ticks)-resumed,seconds=time.monotonic()-start,rss_bytes=rss())
    publish(a.out/'result.json',dict(progress,**output,plan=plan))
    print(packed(dict(completed=len(ticks),reused=resumed,unet=a.steps,seconds=round(time.monotonic()-start,2))))


if __name__=='__main__':
    try:
        run(parse())
    except ValueError as exc:
        raise SystemExit(str(exc))
