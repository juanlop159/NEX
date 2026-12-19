"""Replay one trusted private Encounter take across architectures, including the NEX soundtrack."""
import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools/encounter'))
import movie as m
from worker import require


def export(a):
    origin=m.manifest(a.receipt)['identity']
    require(origin['nex']==m.digest(a.nex) and origin['sources']==m.sources()
            and origin['mode']=='clean' and origin['preview'] is None,'different build or mode')
    a.backend=origin['backend']
    a.mode,a.steps,a.replay='clean',0,True
    specs,*_=m.compile_score(a.nex,origin['job'])
    items=[m.verified_plate(a,s) for s in specs]
    meta=[h for h,_ in items]
    require(origin['inputs']==list(map(m.content,meta)),'other inputs')
    a.out.mkdir(exist_ok=False)
    for i,(_,states) in enumerate(items):
        for j,value in enumerate(states):
            if value is not None:
                np.save(a.out/f'{i}-{j}.npy',value,allow_pickle=False)
    files={p.name:m.digest(p) for p in a.out.iterdir()}
    m.publish(a.out/'index.json',dict(origin=origin,meta=meta,files=files))
    print(m.digest(a.out/'index.json'))


def receive(a):
    start=time.monotonic()
    file=a.states/'index.json'
    require(m.digest(file)==a.sha,'untrusted input')
    index=m.manifest(file)
    ident=index['origin']
    job,meta=ident['job'],index['meta']
    require(ident['mode']=='clean' and ident['sources']==m.sources()
            and len(meta)==3 and ident['inputs']==list(map(m.content,meta)),'stale transfer')
    specs,cam,one,two,cue=m.compile_score(a.nex,job)
    def state(i,j):
        if j==3 or (i==0 and j==2):
            return None
        path=a.states/f'{i}-{j}.npy'
        require(not path.is_symlink() and m.digest(path)==index['files'][path.name],'changed state')
        field=np.load(path,allow_pickle=False)
        require(field.dtype==np.float32 and field.shape==(64,96,1 if j==1 else 4)
                and np.isfinite(field).all(),'state layout')
        return field
    clock=(job,specs,cam,(None,one,two),cue)
    rain=m.shower(a.nex,280,.46) if job['rain'] else None
    prepare,decode=m.decoder(a.weights/'taesd_decoder.safetensors','cpu')
    models={i:m.Frame(h,tuple(state(i,j) for j in range(4)),prepare) for i,h in enumerate(meta)}
    a.mode,a.mp4='clean',False
    a.out.mkdir(exist_ok=False)
    frames=[]
    for k in range(280):
        frames.append(m.shot_frame(a,k,clock,models,rain,decode))
        if k%40==39:
            print(k+1, round(time.monotonic()-start,2),flush=True)
    output=m.finish(a,cue)
    m.publish(a.out/'cpu.json',dict(input=a.sha,backend='cpu',nex=m.digest(a.nex),
              seconds=time.monotonic()-start,rss=m.rss(),frames=frames,**output))


if __name__=='__main__':
    os.environ['NEX_NO_UPDATE']='1'
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('out','nex','receipt','cache','states','weights'):
        p.add_argument('--'+name,type=Path,required=name in ('nex','out'))
    p.add_argument('--sha')
    a=p.parse_args()
    if a.receipt and a.cache and not a.states:
        export(a)
    elif a.states and a.sha and a.weights and not a.receipt:
        receive(a)
    else:
        p.error('use --receipt and --cache or --states, --sha and --weights')
