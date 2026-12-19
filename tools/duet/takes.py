"""A bounded shot list. Share sets, copy verified frames and keep long receipts on disk."""
import argparse
from contextlib import redirect_stdout
import io
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import scene
from plate import m, require, content, publish
from direction_pair import parse, packed, score


def compile_list(nex,line,cast=m.DEFAULT):
    require(line.isprintable() and len(line)<=640,'one printable line')
    items=[x.strip() for x in line.split('/')]
    require(1<=len(items)<=8 and all(items),'use one to eight takes')
    shots=[]
    for item in items:
        # Suffixes replace all options. They never carry mood or music implicitly.
        if shots and item.split()[0].lower() in {'duda','doubt','sonrisa','smile','piano','cuerdas','pluck','pad'}:
            last=shots[-1]['job']
            item=' '.join([*last['pair'],last['room'],item])
        job=parse(nex,item,cast)
        spec,controls,cue=score(nex,job,cast)
        shots.append(dict(job=job,set=content(spec)[:16],sound=content(cue),controls=controls))
    return shots


def run(a):
    require(__debug__,'enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    shots=compile_list(a.nex,a.line,m.manifest(a.cast) if a.cast else m.DEFAULT)
    require(not a.mp4 or (a.render and not a.preview),'full video required')
    require(not a.audio or not (a.preview or a.replay),'audio only')
    require(not a.preview or all(0<=t<160 for t in a.preview),'tick range')
    require(not a.render or (a.weights and a.cache and a.backend),'render assets required')
    execute=a.audio or a.render
    if execute:
        require(a.out and not a.out.is_symlink(),'new output folder')
        for folder in (a.cache,a.weights):
            if folder:
                x,y=folder.resolve(),a.out.resolve()
                require(x!=y and x not in y.parents and y not in x.parents,'independent output')
        a.out.mkdir(parents=True,exist_ok=False)
    compiled=[]
    sets={}
    scores={}
    for i,shot in enumerate(shots):
        key=shot['set']
        reuse=sets.get(key)
        row=dict(job=shot['job'],set=key,sound=shot['sound'])
        if execute:
            folder=a.out/str(i)
            job=a.out/f'{i}.json'
            publish(job,shot['job'])
            opts=SimpleNamespace(**dict(vars(a),job=job,line=None,out=folder,set=None,mode='live',
                reuse=reuse if a.render and not a.preview and a.replay else None,
                export=None,resume=False,pause_after=None,verbose=False))
            if a.audio and shot['sound'] in scores:
                source=scores[shot['sound']]
                audio=m.manifest(source/'audio.json')
                require(content(m.manifest(source/'cue.json'))==shot['sound'],'cue changed')
                folder.mkdir()
                for name in ('audio.json','cue.json','music.wav','accent.wav','air.wav','resonance.wav'):
                    path=source/name
                    require(not path.is_symlink(),'linked score')
                    shutil.copyfile(path,folder/name)
                    if path.suffix=='.wav':
                        require(m.digest(folder/name)==audio['stems'][path.stem],'changed audio')
                row['result']=dict(wav='resonance.wav',lufs=audio['lufs'],copied_from=int(source.name))
            else:
                buf=io.StringIO()
                with redirect_stdout(buf):
                    scene.run(opts)
                row['result']=json.loads(buf.getvalue().splitlines()[-1])
                scores[shot['sound']]=folder
            sets[key]=folder
        compiled.append(row)
    if execute:
        publish(a.out/'takes.json',compiled)
    kind='wav' if a.audio else 'png' if a.preview else 'mp4' if a.mp4 else 'avi'
    brief=dict(takes=len(compiled),sets=0 if a.audio else len({r['set'] for r in compiled}),
               output=kind if execute else 'plan')
    if a.render:
        for field in ('copied','unet'):
            brief[field]=sum(r['result'][field] for r in compiled)
    print(packed(compiled if a.verbose else brief))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('line')
    for key in ('nex','out','weights','cache','cast'):
        p.add_argument('--'+key,type=Path,required=key=='nex')
    act=p.add_mutually_exclusive_group()
    for key in ('render','audio'):
        act.add_argument('--'+key,action='store_true')
    for key in ('mp4','replay','verbose'):
        p.add_argument('--'+key,action='store_true')
    p.add_argument('--preview',type=int,nargs='+')
    p.add_argument('--backend',choices=['metal','cpu','cuda'])
    try:
        run(p.parse_args())
    except ValueError as e:
        raise SystemExit(str(e))
