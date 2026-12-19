"""Four connected camera angles. Default to a plan without downloading or rendering."""
import argparse
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata

import numpy as np
from PIL import Image

from mesh import HERE, m, w, content, digest, require, vector
from look import clock, music, packed, integer
from projector import Actor
from smile import load
import sculpt


def sources():
    return dict(base=sculpt.version(),duet=digest(HERE.parent/'duet/pair.py'),
                **{name:digest(HERE/name) for name in
                   ('read.nex','focus.nex','look.py','projector.py','scene_turn.py')})


def brief(nex,line,cast=m.DEFAULT):
    require(isinstance(line,str) and line.isprintable() and 5<=len(line)<=190,'one short line')
    text=unicodedata.normalize('NFC',line).lower().translate(str.maketrans('áéíóú.,','aeiou  '))
    require(text.isascii() and type(cast) is list and 2<=len(cast)<=64 and
            all(type(x) is list and len(x)==5 and type(x[0]) is str and
            re.fullmatch('[a-z][a-z0-9]{0,23}',x[0]) for x in cast),'invalid text or names')
    names=[x[0] for x in cast]
    require(len(set(names))==len(names),'duplicate cast')
    with tempfile.TemporaryDirectory() as d:
        (Path(d)/'line.txt').write_text(text)
        (Path(d)/'cast.json').write_text(packed(names))
        p=subprocess.run([str(nex.resolve()),'run',str(HERE/'read.nex')],cwd=d,
                         capture_output=True,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=30)
        require(p.returncode==0,'unsupported direction')
    i,j,pier,leave,voice=map(int,vector(p.stdout.strip(),5))
    pair=[names[i],names[j]]
    seeds=[{'nai':8311,'eli':8391,'luz':8337}.get(names[k],8311+cast[k][1]%1000) for k in (i,j)]
    return dict(version='nex-orbit/1',pair=pair,place=['rail','pier'][pier],leave=leave,voice=voice,
                distance=17,near=1,degrees=32,lift=.01,cuts=[82,146,211],delay=56,
                seeds=seeds,start=7)


def compile_job(nex,job,mode='live',cast=m.DEFAULT):
    require(type(job) is dict and set(job)=={'version','pair','place','leave','voice','distance','near',
            'degrees','lift','cuts','delay','seeds','start'} and job['version']=='nex-orbit/1','invalid job')
    require(type(job['pair']) is list and len(job['pair'])==2 and job['pair'][0]!=job['pair'][1]
            and type(job['seeds']) is list and len(job['seeds'])==2 and
            type(job['voice']) is int and job['voice'] in (1,2,5),'pair, seeds or instrument')
    inputs=[]
    for name,seed,sign in zip(job['pair'],job['seeds'],(1,-1)):
        spec=sculpt.plan(name,sign,job['place'],cast)
        req=sculpt.task(spec,job['degrees'],job['start'],seed)
        inputs.append((spec,req))
    rows=clock(nex,job,mode!='rigid')
    return inputs,rows,music(rows,job)


def keypath(cache,spec,req):
    return cache/('orbit-'+content([spec,req])[:20])


def actor_data(a,job,spec,req):
    folder=keypath(a.cache,spec,req)
    require(not folder.is_symlink(),'linked key')
    created=not folder.exists()
    if created:
        require(not a.replay,'missing replay key')
        cmd=[sys.executable,'-B',HERE/'sculpt.py','--nex',a.nex,'--out',folder,'--cache',a.cache,
             '--backend',a.backend,'--weights',a.weights,'--place',job['place'],'--actor',spec['role']['name'],
             '--side',spec['role']['side'],'--seed',req['job']['seed'],'--angle',abs(req['yaw']),
             '--start',req['start']]
        if a.cast:
            cmd+=['--cast',a.cast]
        subprocess.run(list(map(str,cmd)),check=True,stdout=sys.stderr)
    doc=m.manifest(folder/'side.json')
    replay=argparse.Namespace(**dict(vars(a),replay=True))
    ident,meta,mesh,fields,base,mask,steps=sculpt.inputs(replay,spec,req)
    require(not steps and ident==doc['identity'] and doc['control']==digest(folder/'prior.png')
            and doc['matte']==digest(folder/'mask.png'),'changed turn')
    side=load(folder,'side',doc)
    lock=mask[...,0]==0
    require(np.array_equal(side[lock],base[lock]) and doc['locked']==int(lock.sum()),'changed protected region')
    return doc,(mesh,fields,req['yaw'],side,mask),doc['unet'] if created else 0


def save_frame(out,k,actors,controls,mode,decode):
    row=controls[k]
    pixels,stats=actors[int(row[0])].draw(row,mode,decode)
    buf=io.BytesIO()
    Image.fromarray(pixels).save(buf,format='PNG',compress_level=2)
    path=out/f'frame_{k:03d}.png'
    m.seal(path,buf.getvalue())
    return dict(stats,tick=k,role=int(row[0]),yaw=float(row[1]),sha256=digest(path))


def edit(previous,action):
    change={'sostiene':{'leave':0},'hold':{'leave':0},'aparta':{'leave':1},'away':{'leave':1},
            'piano':{'voice':5},'pad':{'voice':2},'cuerdas':{'voice':1},'pluck':{'voice':1},
            'lejos':{'near':0},'far':{'near':0}}
    require(action in change,'unknown edit')
    altered=dict(previous,**change[action])
    require(altered!=previous,'empty edit')
    return altered


def run(a):
    start=time.monotonic()
    os.environ['NEX_NO_UPDATE']='1'
    require(__debug__,'enable assertions')
    a.nex=a.nex.resolve()
    cast=m.manifest(a.cast) if a.cast else m.DEFAULT
    require(not a.mp4 or (a.render and not a.preview and shutil.which('ffmpeg')),'full video needs ffmpeg')
    require(not (a.resume or a.pause_after) or a.render,'render for resume')
    require(not a.audio or not (a.preview or a.replay),'sound only')
    if a.edit:
        require(a.line and not a.edit.is_symlink(),'one edit on a trusted movie')
        old=m.manifest(a.edit/'result.json')
        job=edit(old['identity']['job'],a.line)
    else:
        job=brief(a.nex,a.line,cast) if a.line else m.manifest(a.job)
    a.replay=bool(a.replay or a.resume or a.edit)
    ticks=sorted(set(a.preview)) if a.preview else list(range(280))
    require(all(0<=t<280 for t in ticks) and (a.pause_after is None or
            0<a.pause_after<len(ticks)),'tick or pause range')
    specs,rows,cue=compile_job(a.nex,job,a.mode,cast)
    if a.export:
        require(not a.export.exists() and not a.export.is_symlink(),'fresh job file')
        m.publish(a.export,job)
    if not a.render and not a.audio:
        limit=sum(20+spec['role']['attempts']*33+18+16-req['start'] for spec,req in specs)
        print(packed(dict(frames=len(ticks),fps=20,size=[704,396],max_unet=0 if a.replay else limit,
                          stereo=0 if a.preview else 672000,**(dict(job=job) if a.verbose else {}))))
        return
    require(a.out and not a.out.is_symlink() and a.out.exists()==a.resume,'new output or resume required')
    if a.audio:
        a.out.mkdir(parents=True,exist_ok=False)
        sound=m.sound(a,cue)
        m.publish(a.out/'audio.json',sound)
        print(packed(dict(wav='resonance.wav',lufs=round(sound['lufs'],2))))
        return
    require(a.cache and a.weights and a.backend and not a.cache.is_symlink(),'render settings')
    for p in (a.cache,a.weights,a.edit):
        if p:
            x,y=p.resolve(),a.out.resolve()
            require(x!=y and x not in y.parents and y not in x.parents,'separate inputs and outputs')
    code,binary=sources(),digest(a.nex)
    data=[actor_data(a,job,*item) for item in specs]
    identity=dict(job=job,backend=a.backend,nex=binary,sources=code,inputs=[content(item[0]) for item in data],
                  mode=a.mode,preview=ticks if a.preview else None,mp4=a.mp4)
    saved={}
    if a.edit:
        prev=old['identity']
        require(prev==dict(identity,job=prev['job'],preview=None) and len(old['frames'])==280,
                'cannot reuse different executor, mode or inputs')
        _,original,_=compile_job(a.nex,prev['job'],a.mode,cast)
        saved={k:old['frames'][k] for k in ticks if np.array_equal(rows[k],original[k])}
    progress=m.checkpoint(a,identity,ticks)
    done=progress['frames']
    first=len(done)
    record=dict(first=first,unet=sum(item[2] for item in data),copied=[])
    progress['runs'].append(record)
    actors={}
    for k in ticks[first:]:
        if k in saved:
            rec=saved[k]
            src=a.edit/f'frame_{k:03d}.png'
            require(not src.is_symlink() and rec['tick']==k and digest(src)==rec['sha256'],'bad previous frame')
            dst=a.out/src.name
            m.seal(dst,src.read_bytes())
            require(digest(dst)==rec['sha256'],'copy mismatch')
            record['copied'].append(k)
        else:
            if not actors:
                prepare,tail=m.decoder(a.weights/'taesd_decoder.safetensors',a.backend)
            role=int(rows[k,0])
            if role not in actors:
                actors[role]=Actor(*data[role][1],prepare)
            rec=save_frame(a.out,k,actors,rows,a.mode,tail)
        done.append(rec)
        record.update(count=len(done)-first,seconds=time.monotonic()-start,rss_bytes=m.rss())
        m.publish(a.out/'progress.json',progress)
        if a.pause_after==len(done)-first and len(done)<len(ticks):
            print(packed(dict(paused=len(done))))
            return
    result=m.finish(a,cue) if not a.preview else {}
    require(code==sources() and binary==digest(a.nex),'changed code')
    record.update(count=len(done)-first,seconds=time.monotonic()-start,rss_bytes=m.rss())
    final=dict(progress,**result)
    m.publish(a.out/'result.json',final)
    print(packed(final if a.verbose else dict(frames=len(done),recovered=first,copied=len(record['copied']),
                 unet=record['unet'],seconds=round(record['seconds'],2))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    request=p.add_mutually_exclusive_group(required=True)
    request.add_argument('line',nargs='?')
    request.add_argument('--job',type=Path)
    for name in ('cache','nex','weights','out','cast','export','edit'):
        p.add_argument('--'+name,type=Path,required=name=='nex')
    action=p.add_mutually_exclusive_group()
    for name in ('audio','render'):
        action.add_argument('--'+name,action='store_true')
    p.add_argument('--preview',type=int,nargs='+')
    p.add_argument('--backend',choices=['metal','cpu','cuda'])
    p.add_argument('--mode',choices=['live','geometry','rigid','front'],default='live')
    p.add_argument('--pause-after',type=int)
    for name in ('replay','resume','verbose','mp4'):
        p.add_argument('--'+name,action='store_true')
    try:
        run(p.parse_args())
    except ValueError as e:
        raise SystemExit(str(e))
