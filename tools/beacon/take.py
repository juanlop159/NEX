"""Short portable take lists. Plan by default. No implicit inference, network or overwrites."""
import argparse
import contextlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from engine import (CAST,HERE,budget,change,compile_take,content,digest,identity,
                    m,orbit,plan,render,require,sources)
from lighting import ENV,vector


def select(nex,rows,theme):
    require(theme in ('giro','reflejo','gesto'),'unknown photo selection')
    data=dict(theme=theme,frames=rows[:,[26,11,1,18,51,43,14]].tolist())
    with tempfile.TemporaryDirectory() as td:
        (Path(td)/'contact.json').write_text(orbit.packed(data))
        result=subprocess.check_output([nex.resolve(),'run',HERE/'select.nex'],env=ENV,cwd=td,timeout=30)
    picked=vector(result.strip(),4)
    require(np.all((picked>=3)&(picked<277)) and np.all(picked==np.floor(picked)),'invalid choice')
    ticks=list(map(int,picked))
    require(all(rows[k,11]<.05 and rows[k-3,26]==j==rows[k+3,26]
                for j,k in enumerate(ticks)),'invalid shot')
    return ticks


def prepare(a):
    require(a.line.isprintable() and 1<=len(a.line)<=320,'one short line')
    words=[x.strip() for x in a.line.split('/')]
    require(len(words)<=5 and all(words),'one to five takes')
    previous=None
    old=None
    if a.base:
        require(not a.audio and not a.base.is_symlink(),'trusted visual source required')
        old=m.manifest(a.base/'result.json')['identity']['take']
        previous=compile_take(a.nex,old)[1]
    work=[]
    for i,word in enumerate(words):
        take=change(old,word.split('+')) if old else plan(a.nex,word)
        spec,rows,cue=compile_take(a.nex,take)
        ticks=select(a.nex,rows,a.theme)
        targets=[] if a.audio else (ticks if a.photos else list(range(280)))
        reuse=0
        if previous is not None and not (a.photos and i):
            reuse=sum(np.array_equal(rows[k],previous[k]) for k in targets)
        work.append(dict(take=take,picked=ticks,ticks=targets,new=len(targets)-int(reuse),
                         compiled=(spec,rows,cue)))
        previous,old=rows,take
    return work


def validate(a,folder,task):
    doc=m.manifest(folder/'result.json')
    specs,rows,cue=task['compiled']
    if a.audio:
        require(doc['take']==task['take'] and doc['nex']==digest(a.nex)
                and doc['cue']==content(cue) and doc['sources']==sources(),'different sound')
    else:
        replay=SimpleNamespace(nex=a.nex,backend=a.backend,replay=True,weights=a.weights,cache=a.cache,cast=CAST)
        receipts=[orbit.actor_data(replay,task['take']['job'],*pair)[0] for pair in specs]
        expected=identity(a,task['take'],rows,cue,task['ticks'],receipts)
        require(doc['identity']==expected and len(doc['frames'])==len(task['ticks']),'different render')
        for k,f in zip(task['ticks'],doc['frames']):
            require(f['tick']==k and f['role']==rows[k,0],'frame order')
            verify(folder,f'frame_{k:03d}.png',f['sha256'])
    if not a.photos:
        for stem in ('air','music','accent','resonance'):
            verify(folder,stem+'.wav',doc['audio']['stems'][stem])
        if not a.audio:
            for name in ('film.avi','film.mp4'):
                verify(folder,name,doc['exports'][name])
    return doc


def verify(folder,name,sha):
    path=folder/name
    require(not path.is_symlink() and digest(path)==sha,'changed output '+name)


def run(a):
    os.environ['NEX_NO_UPDATE']='1'
    require(__debug__,'enable assertions')
    a.nex=a.nex.resolve()
    work=prepare(a)
    cold=0 if a.audio or a.base else budget(a.cache,work[0]['compiled'][0])
    changes=[t['new'] for t in work]
    require(a.pause_after is None or (a.render or a.photos) and len(work)==1 and
            0<a.pause_after<len(work[0]['ticks']),'single take for pause')
    if not (a.render or a.audio or a.photos):
        require(not a.resume,'select render, photos or audio to resume')
        return dict(new=changes,picks=[t['picked'] for t in work],max_unet=cold)
    require(a.out and a.out.name not in ('','.','..') and not a.out.is_symlink()
            and a.out.exists()==a.resume,'new output or resume')
    require(0<=cold<=a.steps and a.steps>=0,'insufficient step budget, run a plan')
    if not a.audio:
        require(a.cache and a.weights and a.backend,'supply cache, weights and backend')
    for path in (a.cache,a.weights,a.base):
        if path:
            x,y=path.resolve(),a.out.resolve()
            require(not path.is_symlink() and x!=y and x not in y.parents and y not in x.parents,
                    'separate input and delivery roots')
    recipe=dict(version='beacon-takes/1',binary=digest(a.nex),name=a.line,
                source=digest(Path(__file__)),select=digest(HERE/'select.nex'),engine=sources(),
                type='audio' if a.audio else ('photos' if a.photos else 'film'),
                base=digest(a.base/'result.json') if a.base else None,theme=a.theme,backend=a.backend)
    if a.resume:
        require(recipe==m.manifest(a.out/'request.json'),'different request')
    else:
        a.out.mkdir(parents=True)
        m.publish(a.out/'request.json',recipe)
    book=[]
    parent=(a.base,m.manifest(a.base/'result.json')['identity']['take']) if a.base else None
    total=steps=restored=0
    for i,task in enumerate(work,1):
        folder=a.out/str(i)
        require(not folder.is_symlink(),'linked take')
        complete=(folder/'result.json').exists()
        if complete:
            require(a.resume,'unexpected completed take')
            doc=validate(a,folder,task)
            restored+=1
        else:
            child=SimpleNamespace(nex=a.nex,out=folder,cache=a.cache,weights=a.weights,backend=a.backend,
                                  steps=a.steps-steps,resume=folder.exists(),pause_after=a.pause_after)
            before=len(m.manifest(folder/'progress.json')['frames']) if child.resume and not a.audio else 0
            if a.audio:
                folder.mkdir()
                cue=task['compiled'][2]
                doc=dict(take=task['take'],nex=digest(a.nex),cue=content(cue),sources=sources(),
                         audio=m.sound(child,cue))
                m.publish(folder/'result.json',doc)
            else:
                with contextlib.redirect_stdout(sys.stderr):
                    doc=render(child,task['take'],task['compiled'],task['ticks'],parent)
                if doc is None:
                    return dict(paused=before+a.pause_after)
                total+=doc['runs'][-1]['count']-len(doc['runs'][-1]['copied'])
                steps+=doc['runs'][-1]['unet']
        photos={f['tick']:f['sha256'] for f in doc.get('frames',()) if f['tick'] in task['picked']}
        book.append(dict(take=i,picks=photos,receipt=digest(folder/'result.json'),
                         wav=doc.get('audio',{}).get('stems',{}),media=doc.get('exports',{})))
        parent=(folder,task['take']) if a.render else None
    index=a.out/'catalog.json'
    # JSON object keys are strings on disk, even for numbered stills.
    for row in book:
        row['picks']={str(k):v for k,v in row['picks'].items()}
    if index.exists():
        require(a.resume and m.manifest(index)==book,'catalog mismatch')
    else:
        m.publish(index,book)
    return dict(takes=len(work),new=total,unet=steps,restored=restored)


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('line')
    for key in ('nex','weights','cache','out','base'):
        p.add_argument('--'+key,type=Path,required=key=='nex')
    p.add_argument('--backend',choices=['cpu','metal','cuda'])
    p.add_argument('--steps',type=int,default=0)
    p.add_argument('--theme',choices=['giro','gesto','reflejo'],default='giro')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--pause-after',type=int)
    group=p.add_mutually_exclusive_group()
    for key in ('render','photos','audio'):
        group.add_argument('--'+key,action='store_true')
    return p.parse_args(argv)


if __name__=='__main__':
    try:
        print(orbit.packed(run(parse())))
    except ValueError as error:
        raise SystemExit(str(error))
