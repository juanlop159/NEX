"""One bounded score for full films, edits, frame selects and stereo stems."""
import argparse
import contextlib
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np

import scene_turn as s
from mesh import content,digest,m,require

STEMS=('resonance','music','air','accent')


def score(nex,text):
    require(text.isprintable() and len(text)<=640,'score length')
    slots={}
    tasks=[]
    for raw in text.split('/'):
        require(raw.count('=')==1 and len(tasks)<16,'use name=direction')
        name,body=[v.strip() for v in raw.split('=')]
        require(re.fullmatch('[a-z][a-z0-9_]{0,19}',name) and name not in slots,'unique slot name')
        words=body.split()
        require(words,'empty slot')
        source=None
        if words[0].startswith('@'):
            source=words[0][1:]
            require(source in slots and slots[source]['type']=='film' and len(words)>1,'unknown film')
            prev=slots[source]
            if words[1].isdecimal():
                require(len(words)<=33 and all(re.fullmatch('[0-9]{1,3}',t) and int(t)<280
                                               for t in words[1:]),'invalid frames')
                ticks=list(map(int,words[1:]))
                require(len(ticks)==len(set(ticks)),'duplicate frame')
                task=dict(type='photo',ticks=ticks)
            elif words[1] in STEMS:
                require(set(words[1:])<=set(STEMS) and len(set(words[1:]))==len(words)-1,'stem list')
                task=dict(type='sound',stems=words[1:])
            else:
                require(len(words)==2,'one edit per film')
                job=s.edit(prev['job'],words[1])
                task=dict(type='film',job=job,line=words[1])
        else:
            task=dict(type='film',job=s.brief(nex,body),line=body)
        if task['type']=='film':
            _,rows,cue=s.compile_job(nex,task['job'])
            task.update(audio=content(cue),reuse=0)
            if source:
                original=s.clock(nex,prev['job'])
                task['reuse']=int(np.all(rows==original,axis=1).sum())
        task.update(name=name,source=source)
        slots[name]=task
        tasks.append(task)
    require(sum(t['type']=='film' for t in tasks)<=6,'at most six films')
    return tasks


def copy_checked(src,dst,sha):
    require(not src.is_symlink() and digest(src)==sha,'changed source')
    require(not dst.is_symlink(),'linked selection')
    if not dst.exists():
        with dst.open('xb') as f:
            f.write(src.read_bytes())
    require(digest(dst)==sha,'copy mismatch')
    return sha


def recovered(folder,task,a):
    path=folder/'result.json'
    require(not path.is_symlink(),'linked result')
    doc=m.manifest(path)
    key=doc['identity']
    require(key['job']==task['job'] and key['nex']==digest(a.nex) and key['sources']==s.sources()
            and key['backend']==a.backend and key['mode']=='live' and key['preview'] is None
            and key['mp4'] and len(doc['frames'])==280,'changed film')
    specs,rows,cue=s.compile_job(a.nex,key['job'])
    local=SimpleNamespace(**dict(vars(a),replay=True,cast=None))
    require(key['inputs']==[content(s.actor_data(local,key['job'],*pair)[0]) for pair in specs],
            'changed actor states')
    def verify(name,sha):
        f=folder/name
        require(not f.is_symlink() and digest(f)==sha,'changed '+name)
    for k,frame in enumerate(doc['frames']):
        require(k==frame['tick'] and frame['role']==rows[k,0] and frame['yaw']==rows[k,1],'tick')
        verify(f'frame_{k:03d}.png',frame['sha256'])
    for name in STEMS:
        verify(name+'.wav',doc['audio']['stems'][name])
    for name in ('film.mp4','film.avi'):
        verify(name,doc['exports'][name])
    return doc


def run(a):
    require(__debug__ and (not a.resume or a.replay),'enable assertions, resume requires replay')
    tasks=score(a.nex,a.text)
    info=dict(films=sum(t['type']=='film' for t in tasks),reuse=sum(t.get('reuse',0) for t in tasks),
              photos=sum(len(t.get('ticks',())) for t in tasks),stems=sum(len(t.get('stems',())) for t in tasks))
    if not (a.replay or a.generate):
        print(s.packed(dict(plan=info)))
        return
    require(a.out and a.backend and a.weights and a.cache,'need out, backend, weights, cache')
    for p in (a.cache,a.weights):
        x,y=p.resolve(),a.out.resolve()
        require(x!=y and x not in y.parents and y not in x.parents,'separate inputs and outputs')
    require(not a.out.is_symlink() and a.out.exists()==a.resume,'new output or explicit resume')
    a.out.mkdir(parents=True,exist_ok=a.resume)
    progress=a.out/'progress.json'
    require(not progress.is_symlink() and not (a.out/'book.json').exists(),'completed or linked batch')
    plan=a.out/'score.json'
    if a.resume:
        require(not plan.is_symlink() and m.manifest(plan)==tasks,'changed score')
    else:
        m.publish(plan,tasks)
        m.publish(progress,{})
    prior=m.manifest(progress)
    require(set(prior)=={t['name'] for t in tasks[:len(prior)]}
            and all(prior[t['name']]['task']==t for t in tasks[:len(prior)]),'changed batch')
    restored=0
    book={}
    unet=0
    for task in tasks:
        name,source=task['name'],task['source']
        folder=a.out/name
        prev=a.out/source if source else None
        require(not folder.is_symlink(),'linked slot')
        if task['type']=='film':
            log=a.out/(name+'.log')
            require(not log.is_symlink(),'linked log')
            args=SimpleNamespace(nex=a.nex,cast=None,line=task['line'],out=folder,cache=a.cache,
                 backend=a.backend,weights=a.weights,replay=a.replay,edit=prev,mp4=True,
                 mode='live',render=True,preview=None,audio=False,resume=False,pause_after=None,
                 export=None,verbose=False)
            if folder.exists() and (folder/'result.json').exists():
                require(a.resume,'existing film')
                with log.open('a') as stream, contextlib.redirect_stdout(stream):
                    doc=recovered(folder,task,a)
                restored+=1
            else:
                require(name not in prior,'lost film')
                args.resume=folder.exists()
                require(not args.resume or a.resume,'unexpected existing folder')
                with log.open('a') as stream, contextlib.redirect_stdout(stream):
                    s.run(args)
                doc=m.manifest(folder/'result.json')
            runs=doc['runs']
            result=dict(frames=len(doc['frames']),copied=sum(len(r['copied']) for r in runs),
                        unet=sum(r['unet'] for r in runs),recovered=runs[-1]['first'],
                        seconds=round(runs[-1]['seconds'],2))
            require(doc['identity']['job']==task['job'] and result['copied']==task['reuse'] and
                    content(m.manifest(folder/'cue.json'))==task['audio'],'score drift')
            unet+=result['unet']
            book[name]=dict(task=task,result=result,receipt=digest(folder/'result.json'))
        else:
            require(not prev.is_symlink() and digest(prev/'result.json')==book[source]['receipt'],'changed reel')
            doc=m.manifest(prev/'result.json')
            folder.mkdir(exist_ok=a.resume)
            files={}
            for tick in task.get('ticks',()):
                key=f'frame_{tick:03d}.png'
                frame=doc['frames'][tick]
                require(frame['tick']==tick,'frame index')
                files[key]=copy_checked(prev/key,folder/key,frame['sha256'])
            for stem in task.get('stems',()):
                key=stem+'.wav'
                files[key]=copy_checked(prev/key,folder/key,doc['audio']['stems'][stem])
            book[name]=dict(task=task,files=files)
        if name in prior:
            require(book[name]==prior[name],'changed previous slot')
        else:
            m.publish(progress,book)
    m.publish(a.out/'book.json',book)
    print(s.packed(dict(info,unet=unet,restored=restored)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('text')
    for key in ('nex','out','cache','weights'):
        p.add_argument('--'+key,type=Path,required=key=='nex')
    p.add_argument('--backend',choices=('cpu','metal','cuda'))
    p.add_argument('--resume',action='store_true')
    action=p.add_mutually_exclusive_group()
    for key in ('replay','generate'):
        action.add_argument('--'+key,action='store_true')
    try:
        run(p.parse_args())
    except ValueError as exc:
        raise SystemExit(str(exc))
