"""Execute an immutable take. NEX owns the time signals, Python hosts the neural backends."""
import os
from pathlib import Path
import shutil
import time

import numpy as np

from lighting import HERE,axis,Player,orbit,digest,require,m,content,control,track

CAST=HERE/'cast.json'


def sources():
    return dict(axis=axis.sources(),**{f:digest(HERE/f) for f in
                ('cast.json','engine.py','lighting.py','sweep.nex')})


def plan(nex,line):
    require(type(line) is str and line.isprintable() and 5<=len(line)<=220,'invalid direction')
    text,*edits=line.split('+')
    require(len(edits)<=4 and len(set(edits))==len(edits),'duplicate or excessive options')
    job=orbit.brief(nex,text.strip(),m.manifest(CAST))
    return change(dict(version='nex-beacon/1',job=job,
                  actor=dict(amplitude=1,nod=0,pace=1,peak=60),
                  speed=1.,density=.55,follow=False),edits)


def change(previous,edits):
    take=previous.copy()
    for raw in edits:
        word=raw.lower().strip()
        if word in ('pulso','pulse'):
            take.update(follow=True)
        elif word in ('bruma','mist'):
            take.update(density=.97)
        elif word in ('claro','clear'):
            take.update(density=0.)
        elif word in ('rapido','rápido','fast'):
            take.update(speed=1.35)
        elif word in ('lento','slow'):
            take.update(speed=.7)
        else:
            job,actor=axis.change(take['job'],take['actor'],word)
            take.update(job=job,actor=actor)
        require(take!=previous,'empty edit')
        previous=take.copy()
    return take


def compile_take(nex,take):
    require(type(take) is dict and set(take)=={'version','job','actor','speed','density','follow'}
            and take['version']=='nex-beacon/1' and type(take['follow']) is bool,'take schema')
    specs,rows,cue=axis.timeline(nex,take['job'],take['actor'],m.manifest(CAST))
    stage=control(nex,rows,take['speed'],take['density'])
    return specs,stage,track(stage,cue) if take['follow'] else cue


def budget(cache,specs):
    # Upper bound for cold work. Each portrait attempt may include a
    # refinement. A pre-existing state still has to pass all input checks.
    return sum(33*spec['role']['attempts']+18+spec['job']['steps']+
               req['job']['steps']-req['start'] for spec,req in specs
               if not cache or not orbit.keypath(cache,spec,req).exists())


def identity(a,take,rows,cue,ticks,receipts):
    return dict(take=take,sources=sources(),nex=digest(a.nex),backend=a.backend,
                rows=content(rows.tolist()),audio=content(cue),ticks=ticks,
                inputs=[content(receipt) for receipt in receipts])


def parent_frames(a,folder,original,key,rows,ticks):
    doc=m.manifest(folder/'result.json')
    source=doc['identity']
    _,clock,cue=compile_take(a.nex,original)
    expected=dict(key,take=original,rows=content(clock.tolist()),audio=content(cue),ticks=list(range(280)))
    require(source==expected and len(doc['frames'])==280,'different source lineage')
    reuse={}
    for k in ticks:
        if np.array_equal(clock[k],rows[k]):
            rec=doc['frames'][k]
            reuse[k]=axis.validated(folder,rec,k),rec
    return reuse


def render(a,take,compiled,ticks,parent=None):
    start=time.monotonic()
    os.environ['NEX_NO_UPDATE']='1'
    require(__debug__ and a.backend in ('metal','cpu','cuda') and a.cache and a.weights,'render setup')
    require(not a.out.is_symlink() and (a.out.exists()==a.resume),'new or unfinished output')
    for path in [a.cache,a.weights]+([parent[0]] if parent else []):
        x,y=path.resolve(),a.out.resolve()
        require(not path.is_symlink() and x!=y and x not in y.parents and y not in x.parents,
                'separate inputs and output')
    require(type(ticks) is list and ticks and sorted(set(ticks))==ticks and
            all(type(t) is int and 0<=t<280 for t in ticks),'frame indices')
    require(a.pause_after is None or 0<a.pause_after<len(ticks),'pause range')
    a.mp4=len(ticks)==280
    require(not a.mp4 or shutil.which('ffmpeg'),'FFmpeg required')
    specs,rows,cue=compiled
    a.cast=CAST
    limit=budget(a.cache,specs)
    require(limit<=a.steps,'insufficient diffusion budget')
    a.replay=bool(a.resume or parent or not limit)
    data=[orbit.actor_data(a,take['job'],*spec) for spec in specs]
    unet=sum(x[2] for x in data)
    require(unet<=limit,'sampling exceeded plan')
    ident=identity(a,take,rows,cue,ticks,[x[0] for x in data])
    saved=parent_frames(a,*parent,ident,rows,ticks) if parent else {}
    checkpoint=m.checkpoint(a,ident,ticks)
    done=checkpoint['frames']
    first=len(done)
    record=dict(first=first,copied=[],unet=unet)
    checkpoint['runs'].append(record)
    players={}
    try:
        for k in ticks[first:]:
            if k in saved:
                path,rec=saved[k]
                dest=a.out/path.name
                m.seal(dest,path.read_bytes())
                require(digest(dest)==rec['sha256'],'copied frame changed')
                record['copied'].append(k)
            else:
                role=int(rows[k,0])
                if not players:
                    prepare,tail=m.decoder(a.weights/'taesd_decoder.safetensors',a.backend)
                if role not in players:
                    players[role]=Player(a.nex,*data[role][1],prepare)
                rec=orbit.save_frame(a.out,k,players,rows,'live',tail)
            done.append(rec)
            record.update(count=len(done)-first,seconds=time.monotonic()-start,rss_bytes=m.rss())
            m.publish(a.out/'progress.json',checkpoint)
            if len(done)<len(ticks) and a.pause_after==len(done)-first:
                return None
    finally:
        for player in players.values():
            player.mesh.raster.close()
    media=m.finish(a,cue) if a.mp4 else {}
    require(ident['sources']==sources() and ident['nex']==digest(a.nex),'changed renderer')
    record.update(count=len(done)-first,seconds=time.monotonic()-start,rss_bytes=m.rss())
    result=dict(checkpoint,**media)
    m.publish(a.out/'result.json',result)
    return result
