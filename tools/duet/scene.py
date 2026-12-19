"""Two independent performances in one neural field. Planning is the default."""
import argparse
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

import plate
from plate import m, w, require, digest, HERE, content, publish, integer, seal
from direction_pair import parse, score, packed
from pair import Stage
from smile import load


def sources():
    return dict(plate.sources(),**{name:digest(HERE/name) for name in
        ('scene.py','pair.py','read.nex','direction_pair.py','beat.nex')})


def obtain(a,spec):
    folder=a.set
    steps=0
    require(not folder.is_symlink() and not a.cache.is_symlink(),'linked input')
    if not folder.exists():
        require(not a.replay,'missing replay set')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'spec.json'
            publish(path,spec)
            subprocess.run([sys.executable,'-B',HERE/'plate.py','--spec',path,'--out',folder,
                '--cache',a.cache,'--weights',a.weights,'--nex',a.nex,'--backend',a.backend],
                check=True,stdout=sys.stderr)
        steps=m.manifest(folder/'plate.json')['unet']
    receipt=m.manifest(folder/'plate.json')
    require(receipt['source']==plate.sources() and receipt['nex']==digest(a.nex) and
            receipt['weights']==plate.WEIGHTS and receipt['backend']==a.backend and
            receipt['spec']==spec and receipt['free'] is False,'wrong set')
    z=load(folder,'plate',receipt)
    # Even for a newly generated plate, the following stage is read only.
    replay=SimpleNamespace(**dict(vars(a),replay=True))
    people,ref,mask=plate.bind(a.nex,[plate.slot(replay,spec,r) for r in spec['roles']],spec['spacing'])
    locked=mask[...,0]==1
    require(receipt['people']==plate.describe(people) and receipt['anchor']==w.fingerprint(ref)
            and receipt['mask']==w.fingerprint(mask) and np.array_equal(z[locked],ref[locked]),'cast drift')
    lids=z.copy()
    for p in people:
        lids[p['change']]=p['closed'][p['change']]
    return (people,z,lids),receipt,steps


def finish(a,cue):
    with tempfile.TemporaryDirectory(dir=a.out) as folder:
        temp=Path(folder)
        for k in range(160):
            name=f'frame_{k:03d}.png'
            os.link(a.out/name,temp/name)
        run=SimpleNamespace(out=temp,nex=a.nex.resolve(),mp4=a.mp4)
        result=dict(audio=m.sound(run,cue),exports=m.write_movie(run,160))
        for src in temp.iterdir():
            if src.suffix in ('.avi','.wav','.json','.mp4'):
                dst=a.out/src.name
                if dst.exists():
                    require(not dst.is_symlink() and digest(dst)==digest(src),'conflicting media')
                else:
                    os.link(src,dst)
        return result


def frame(folder,k,stage,controls,mode,tail):
    data,minimum,error=stage.frame(k,controls,mode,tail)
    buf=io.BytesIO()
    Image.fromarray(data).save(buf,format='PNG',compress_level=2)
    path=folder/f'frame_{k:03d}.png'
    seal(path,buf.getvalue())
    return dict(tick=k,sha256=digest(path),minimum=minimum,residual=error)


def same_ticks(before,after):
    return [k for k in range(160) if all(np.array_equal(x[k],y[k]) for x,y in zip(before,after))]


def reuse(a,identity,controls,cast):
    if not a.reuse:
        return {}
    previous=m.manifest(a.reuse/'result.json')
    old=previous['identity']
    require(not a.reuse.is_symlink() and old['preview'] is None and
            old==dict(identity,job=old['job'],preview=None) and len(previous['frames'])==160,
            'different build, set or mode')
    _,saved,_=score(a.nex,old['job'],cast)
    return {k:previous['frames'][k] for k in same_ticks(saved,controls)}


def run(a):
    start=time.monotonic()
    os.environ['NEX_NO_UPDATE']='1'
    require(__debug__,'enable assertions')
    a.nex=a.nex.resolve()
    cast=m.manifest(a.cast) if a.cast else m.DEFAULT
    job=parse(a.nex,a.line,cast) if a.line else m.manifest(a.job)
    spec,controls,cue=score(a.nex,job,cast)
    ticks=sorted(set(a.preview)) if a.preview else list(range(160))
    require(all(integer(k,0,159) for k in ticks),'tick range')
    require(not a.mp4 or (a.render and not a.preview and shutil.which('ffmpeg')),'full render and ffmpeg required')
    require(not (a.reuse or a.resume or a.pause_after) or (a.render and a.replay),'edit/resume needs replay')
    require(not a.pause_after or 0<a.pause_after<len(ticks),'pause range')
    require(not a.audio or not (a.preview or a.replay),'audio only')
    if a.export:
        require(not a.export.exists() and not a.export.is_symlink(),'fresh job file required')
        publish(a.export,job)
    if a.audio:
        require(a.out and not a.out.is_symlink(),'fresh audio folder')
        a.out.mkdir(parents=True,exist_ok=False)
        result=m.sound(a,cue)
        publish(a.out/'audio.json',result)
        print(packed(dict(wav='resonance.wav',lufs=result['lufs'])))
        return
    if not a.render:
        print(packed(dict(size=[704,396],frames=len(ticks),fps=20,
            stereo=0 if a.preview else 384000,set=content(spec)[:16],job=job if a.verbose else None)))
        return
    require(a.out and a.cache and a.weights and a.backend,'out, cache, weights and backend required')
    a.set=a.set or a.cache/('duet-'+content(spec)[:16])
    require(not a.out.is_symlink() and a.resume==a.out.exists(),'need fresh output or --resume')
    for directory in (a.cache,a.set,a.reuse,a.weights):
        if directory:
            x,y=a.out.resolve(),directory.resolve()
            require(x!=y and x not in y.parents and y not in x.parents,'independent output')
    code,binary=sources(),digest(a.nex)
    fields,doc,steps=obtain(a,spec)
    identity=dict(job=job,inputs=content(doc),sources=code,nex=binary,backend=a.backend,
                  mode=a.mode,mp4=a.mp4,preview=ticks if a.preview else None)
    saved=reuse(a,identity,controls,cast)
    progress=m.checkpoint(a,identity,ticks)
    done=progress['frames']
    first=len(done)
    record=dict(first=first,unet=steps,copied=[])
    progress['runs'].append(record)
    stage=None
    for k in ticks[first:]:
        if k in saved:
            src=a.reuse/f'frame_{k:03d}.png'
            rec=saved[k]
            require(rec['tick']==k and not src.is_symlink() and digest(src)==rec['sha256'],'changed source frame')
            dst=a.out/src.name
            seal(dst,src.read_bytes())
            require(digest(dst)==rec['sha256'],'copy changed')
            record['copied'].append(k)
        else:
            if stage is None:
                prepare,tail=m.decoder(a.weights/'taesd_decoder.safetensors',a.backend)
                stage=Stage(*fields,prepare,job['room']=='jazz')
            rec=frame(a.out,k,stage,controls,a.mode,tail)
        done.append(rec)
        record.update(count=len(done)-first,seconds=time.monotonic()-start,rss_bytes=m.rss())
        publish(a.out/'progress.json',progress)
        if len(done)-first==a.pause_after and len(done)<len(ticks):
            print(packed(dict(paused=len(done))))
            return
    output=finish(a,cue) if not a.preview else {}
    require(code==sources() and binary==digest(a.nex),'code changed')
    record.update(count=len(done)-first,seconds=time.monotonic()-start,rss_bytes=m.rss())
    result=dict(progress,**output)
    publish(a.out/'result.json',result)
    brief=dict(frames=len(done),resumed=first,copied=len(record['copied']),unet=steps,
               seconds=round(record['seconds'],2))
    print(packed(result if a.verbose else brief))


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    request=p.add_mutually_exclusive_group(required=True)
    request.add_argument('line',nargs='?')
    request.add_argument('--job',type=Path)
    action=p.add_mutually_exclusive_group()
    for name in ('render','audio'):
        action.add_argument('--'+name,action='store_true')
    for name in ('nex','out','set','weights','cache','cast','export','reuse'):
        p.add_argument('--'+name,type=Path,required=name=='nex')
    p.add_argument('--backend',choices=['metal','cpu','cuda'])
    p.add_argument('--mode',choices=['live','still','lips'],default='live')
    p.add_argument('--preview',nargs='+',type=int)
    p.add_argument('--pause-after',type=int)
    for name in ('verbose','mp4','replay','resume'):
        p.add_argument('--'+name,action='store_true')
    return p.parse_args()


if __name__=='__main__':
    try:
        run(cli())
    except ValueError as e:
        raise SystemExit(str(e))
