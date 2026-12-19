"""One direction, up to five independent variations. Opt in to audio or picture rendering."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import movie as m
from director import invoke, vector
from worker import require


def expand(nex,line,cast=m.DEFAULT):
    require(3<=len(line)<=360 and line.isprintable(),'one compact direction')
    base,*edits=[x.strip().lower().replace('ó','o') for x in line.split('/')]
    require(len(edits)<=5 and all(x and x.isascii() for x in edits),'up to five edits')
    initial=m.program(nex,base,cast)
    fields=('farewell','rain','voice')
    raw=invoke(nex,'agent/variants.nex',{
        'base.json':m.packed([initial[k] for k in fields]),'edits.json':m.packed(edits)})
    require(len(raw)==len(edits),'edit count')
    jobs=[initial]
    for row in raw:
        job=dict(initial,**dict(zip(fields,map(int,vector(row,3)))))
        require(job not in jobs,'duplicate variation')
        jobs.append(job)
    return jobs


def run(a):
    require(__debug__,'enable assertions')
    cast=m.manifest(a.cast) if a.cast else m.DEFAULT
    jobs=expand(a.nex,a.line,cast)
    require(not a.audio or not (a.weights or a.backend or a.cache or a.mp4 or a.preview or a.replay),
            'audio does not use images')
    require(not a.preview or not a.mp4 and min(a.preview)>=0 and max(a.preview)<280,'preview range')
    require(not a.render or a.audio or a.backend and a.weights and a.cache,'picture inputs')
    require(not a.render or a.out and not a.out.is_symlink() and not a.out.exists(),'fresh output')
    if a.cache and a.out:
        require(not a.cache.is_symlink() and a.cache.resolve()!=a.out.resolve()
                and a.out.resolve() not in a.cache.resolve().parents
                and a.cache.resolve() not in a.out.resolve().parents,'separate cache')
    scores=[m.compile_score(a.nex,j,cast) for j in jobs]
    assert all(c[0]==scores[0][0] for c in scores)
    budget=60+sum(s['role']['attempts']*33+18 for s in scores[0][0][1:])
    receipt=dict(versions=len(jobs),frames=0 if a.audio else len(set(a.preview or range(280))),
                 samples=0 if a.preview else 672000,max_unet=0 if a.audio or a.replay else budget,
                 jobs=list(map(m.content,jobs)))
    print(m.packed(receipt))
    if not a.render:
        return
    a.out.mkdir(parents=True,exist_ok=False)
    paths=[]
    for i,job in enumerate(jobs):
        path=a.out/f'{i}.json'
        m.publish(path,job)
        paths.append(path)
    for i,score in enumerate(scores):
        folder=a.out/str(i)
        if a.audio:
            folder.mkdir()
            audio=m.sound(SimpleNamespace(out=folder,nex=a.nex),score[-1])
            m.publish(folder/'result.json',dict(audio=audio,nex=m.digest(a.nex),
                      job=receipt['jobs'][i],sources=m.sources()))
        else:
            opts=['--nex',str(a.nex),'--job',str(paths[i]),'--render','--out',str(folder),
                  '--backend',a.backend,'--weights',str(a.weights),'--cache',str(a.cache)]
            if a.cast:
                opts+=['--cast',str(a.cast)]
            if a.mp4:
                opts.append('--mp4')
            if a.preview:
                opts+=['--preview',*map(str,a.preview)]
            if i or a.replay:
                opts.append('--replay')
            m.run(m.parse(opts))
    m.publish(a.out/'batch.json',receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('line')
    for key in ('cast','out','nex','cache','weights'):
        p.add_argument('--'+key,type=Path,required=key=='nex')
    for key in ('mp4','render','audio','replay'):
        p.add_argument('--'+key,action='store_true')
    p.add_argument('--backend',choices=('metal','cpu','cuda'))
    p.add_argument('--preview',nargs='+',type=int)
    try:
        run(p.parse_args())
    except ValueError as e:
        raise SystemExit(str(e))
