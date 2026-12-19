"""Direct a two-person scene. Separate incremental takes with / and keep each output."""
import argparse
import os
from pathlib import Path
import shutil
import time

import numpy as np

from volume import HERE, Performer, orbit, skeleton, m, digest, require, content


def sources():
    return dict(orbit=orbit.sources(),**{p.name:digest(p) for p in HERE.iterdir()
                                        if p.suffix in ('.py','.nex')})


def timeline(nex,job,performance,cast=m.DEFAULT):
    specs,rows,cue=orbit.compile_job(nex,job,cast=cast)
    joints=skeleton(nex,job,performance,rows)
    active=joints[np.arange(len(rows)),rows[:,0].astype(int)]
    if performance['nod']:
        accent=job['delay']+performance['peak']
        require(active[accent,11]==1,'offscreen gesture')
        cue['notes'].append([accent,64 if job['place']=='rail' else 67,11,.087,.31,-1])
    return specs,np.hstack((rows,active)),cue


def change(job,action,word):
    if word in ('asiente','nod'):
        require(not action['nod'] and action['amplitude']>0,'empty edit')
        return job,dict(action,nod=1)
    return orbit.edit(job,word),action


def validated(folder,record,k):
    src=folder/f'frame_{k:03d}.png'
    require(not src.is_symlink() and record['tick']==k and digest(src)==record['sha256'],'bad edit source')
    return src


def render(a,job,action,compiled,ticks,previous):
    start=time.monotonic()
    specs,rows,cue=compiled
    version,binary=sources(),digest(a.nex)
    data=[orbit.actor_data(a,job,*item) for item in specs]
    identity=dict(job=job,performance=action,backend=a.backend,nex=binary,sources=version,
                  inputs=[content(item[0]) for item in data],preview=ticks if a.preview else None,mp4=a.mp4)
    reuse={}
    if previous:
        folder,doc,original=previous
        prev=doc['identity']
        require(prev==dict(identity,job=prev['job'],performance=prev['performance'],preview=None)
                and len(doc['frames'])==280,'incompatible edit source')
        for k in ticks:
            if np.array_equal(original[k],rows[k]):
                rec=doc['frames'][k]
                reuse[k]=(validated(folder,rec,k),rec)
    progress=m.checkpoint(a,identity,ticks)
    done=progress['frames']
    first=len(done)
    run=dict(first=first,unet=sum(item[2] for item in data),copied=[])
    progress['runs'].append(run)
    actors={}
    try:
        for k in ticks[first:]:
            if k in reuse:
                src,rec=reuse[k]
                dst=a.out/src.name
                m.seal(dst,src.read_bytes())
                require(digest(dst)==rec['sha256'],'copy mismatch')
                run['copied'].append(k)
            else:
                if not actors:
                    prepare,tail=m.decoder(a.weights/'taesd_decoder.safetensors',a.backend)
                role=int(rows[k,0])
                if role not in actors:
                    actors[role]=Performer(a.nex,*data[role][1],prepare)
                rec=orbit.save_frame(a.out,k,actors,rows,'live',tail)
            done.append(rec)
            run.update(count=len(done)-first,seconds=time.monotonic()-start,rss_bytes=m.rss())
            m.publish(a.out/'progress.json',progress)
            if a.pause_after==len(done)-first and len(done)<len(ticks):
                return None,dict(paused=len(done))
    finally:
        for actor in actors.values():
            actor.mesh.raster.close()
    result=m.finish(a,cue) if not a.preview else {}
    require(version==sources() and binary==digest(a.nex),'changed code')
    run.update(count=len(done)-first,seconds=time.monotonic()-start,rss_bytes=m.rss())
    final=dict(progress,**result)
    m.publish(a.out/'result.json',final)
    return (a.out,final,rows),dict(frames=len(done),recovered=first,copied=len(run['copied']),
                                    unet=run['unet'],seconds=round(run['seconds'],2))


def run(a):
    os.environ['NEX_NO_UPDATE']='1'
    require(__debug__,'enable assertions')
    a.nex=a.nex.resolve()
    cast=m.manifest(a.cast) if a.cast else m.DEFAULT
    require(a.line.isprintable() and len(a.line)<=250,'one line')
    words=[word.strip() for word in a.line.split('/')]
    require(all(words) and len(words)<=4,'one to four takes')
    require(not a.audio or not (a.replay or a.preview or a.edit or a.still),'audio options')
    require(not (a.resume or a.pause_after is not None) or a.render,'render for resume')
    require(len(words)==1 or not (a.pause_after or a.preview or a.resume),'single take for pause, resume or stills')
    require(not a.edit or not (a.still or a.edit.is_symlink()),'trusted source required')
    ticks=sorted(set(a.preview)) if a.preview else list(range(280))
    require(0<=ticks[0]<=ticks[-1]<280 and (a.pause_after is None or
            0<a.pause_after<len(ticks)),'frame or pause range')
    a.mp4=not a.preview
    a.replay=bool(a.replay or a.resume or a.edit)
    previous=None
    if a.edit:
        doc=m.manifest(a.edit/'result.json')
        job,act=[doc['identity'][k] for k in ('job','performance')]
        previous=(a.edit,doc,timeline(a.nex,job,act,cast)[1])
        job,act=change(job,act,words[0])
    else:
        job=orbit.brief(a.nex,words[0],cast)
        act=dict(amplitude=int(not a.still),pace=1,nod=0,peak=60)
    # Compile every requested change before creating any folders.
    plan=[]
    for i,word in enumerate(words):
        if i:
            job,act=change(job,act,word)
        plan.append((job,act,timeline(a.nex,job,act,cast)))
    if not a.render and not a.audio:
        print(orbit.packed(dict(takes=len(plan),frames=len(ticks),fps=20,
                   changed=[int(np.any(b[2][1]!=c[2][1],axis=1).sum()) for b,c in zip(plan,plan[1:])],
                   **(dict(plan=[item[:2] for item in plan]) if a.verbose else {}))))
        return
    require(a.out and a.out.name not in ('','.','..'),'choose an output')
    if a.render:
        require(a.cache and a.weights and a.backend and not a.cache.is_symlink(),'render settings')
        require(not a.mp4 or shutil.which('ffmpeg'),'ffmpeg required')
    folders=[a.out]+[a.out.with_name(a.out.name+'-'+str(i+1)) for i in range(1,len(plan))]
    for out in folders:
        require(not out.is_symlink() and out.exists()==a.resume,'new output or resume required')
        for p in (a.cache,a.weights,a.edit):
            if p:
                x,y=p.resolve(),out.resolve()
                require(x!=y and x not in y.parents and y not in x.parents,'separate inputs and outputs')
    summaries=[]
    for a.out,(job,act,compiled) in zip(folders,plan):
        if a.audio:
            a.out.mkdir(parents=True,exist_ok=False)
            result=m.sound(a,compiled[2])
            m.publish(a.out/'audio.json',result)
            summaries.append(dict(lufs=round(result['lufs'],2)))
        else:
            previous,summary=render(a,job,act,compiled,ticks,previous)
            summaries.append(summary)
            a.replay=True
    print(orbit.packed(summaries))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('line')
    for name in ('cache','nex','out','weights','edit','cast'):
        p.add_argument('--'+name,type=Path,required=name=='nex')
    p.add_argument('--backend',choices=['metal','cpu','cuda'])
    for name in ('replay','resume','verbose','still'):
        p.add_argument('--'+name,action='store_true')
    p.add_argument('--pause-after',type=int)
    p.add_argument('--preview',type=int,nargs='+')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--render',action='store_true')
    mode.add_argument('--audio',action='store_true')
    try:
        run(p.parse_args())
    except ValueError as e:
        raise SystemExit(str(e))
