"""Private replay, from trusted Metal states to a CPU decode. Never distribute weights."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/axis'))
from direct import m, require, orbit, timeline, sources, digest, content, Performer
from mesh import Mesh, w


def export(a):
    doc=m.manifest(a.receipt)
    ident=doc['identity']
    require(ident['sources']==sources() and ident['nex']==digest(a.nex)
            and ident['preview'] is None and len(doc['frames'])==280,'mismatched movie')
    a.replay,a.backend=True,ident['backend']
    specs,_,_=timeline(a.nex,ident['job'],ident['performance'])
    entries=[orbit.actor_data(a,ident['job'],*p) for p in specs]
    require(not any(i[2] for i in entries) and ident['inputs']==[content(i[0]) for i in entries],'input mismatch')
    data={}
    metadata=[]
    for i,(receipt,(mesh,fields,_,side,mask),_) in enumerate(entries):
        metadata.append(dict(side=receipt,info=mesh.info))
        for j,x in enumerate((*fields[:3],side,mask)):
            data[f'f{i}{j}']=x
    with a.out.open('xb') as out:
        np.savez(out,meta=json.dumps(dict(origin=ident,inputs=metadata)),**data)
    print(digest(a.out))


def restore(a):
    require(not a.states.is_symlink() and digest(a.states)==a.sha,'untrusted transfer')
    with np.load(a.states,allow_pickle=False) as data:
        doc=json.loads(data['meta'].item())
        ident=doc['origin']
        require(ident['sources']==sources() and ident['preview'] is None
                and ident['inputs']==[content(i['side']) for i in doc['inputs']],'stale build')
        specs,rows,cue=timeline(a.nex,ident['job'],ident['performance'])
        models=[]
        for i,(_,req) in enumerate(specs):
            state=doc['inputs'][i]
            mesh=Mesh(a.nex,state['info'])
            fields=[data[f'f{i}{j}'] for j in range(5)]
            for j,x in enumerate(fields):
                require(x.shape==(64,96,1 if j in (1,4) else 4) and x.dtype==np.float32
                        and np.isfinite(x).all(),'invalid array')
            z,matte,lid,side,mask=fields
            receipt=state['side']
            require(receipt['identity']['request']==req and w.fingerprint(side)==receipt['sha256']
                    and w.fingerprint(mask)==receipt['identity']['mask'],'different turn')
            models.append((mesh,(z,matte,lid,None),req['yaw'],side,mask))
    return models,rows,cue


def receive(a):
    start=time.monotonic()
    models,rows,cue=restore(a)
    a.mp4=False
    ticks=sorted(set(a.preview)) if a.preview else range(280)
    require(0<=ticks[0]<=ticks[-1]<280,'ticks')
    prepare,tail=m.decoder(a.weights/'taesd_decoder.safetensors','cpu')
    a.out.mkdir(exist_ok=False)
    frames=[]
    actors={}
    try:
        for k in ticks:
            role=int(rows[k,0])
            if role not in actors:
                for actor in actors.values():
                    actor.mesh.raster.close()
                actors.clear()
                actors[role]=Performer(a.nex,*models[role],prepare)
            frames.append(orbit.save_frame(a.out,k,actors,rows,'live',tail))
            if (k+1)%40==0:
                print(k+1,round(time.monotonic()-start,2),m.rss(),flush=True)
    finally:
        for actor in actors.values():
            actor.mesh.raster.close()
    media=m.finish(a,cue) if not a.preview else {}
    m.publish(a.out/'cpu.json',dict(input=a.sha,nex=digest(a.nex),backend='cpu',frames=frames,
              seconds=time.monotonic()-start,rss_bytes=m.rss(),**media))


if __name__=='__main__':
    os.environ['NEX_NO_UPDATE']='1'
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for key in ('receipt','cache','nex','out','weights','states'):
        p.add_argument('--'+key,type=Path,required=key in ('nex','out'))
    p.add_argument('--sha')
    p.add_argument('--preview',nargs='+',type=int)
    a=p.parse_args()
    if a.receipt and a.cache and not (a.states or a.preview):
        export(a)
    elif a.weights and a.states and a.sha and not a.receipt:
        receive(a)
    else:
        p.error('export with --receipt --cache or replay with --states --sha --weights')
