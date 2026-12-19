"""Use a trusted index to replay both reconstructed views with a verified CPU decoder."""
import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/orbit'))
import scene_turn as s
from mesh import Mesh, m, w, require, digest, content


def export(a):
    ident=m.manifest(a.receipt)['identity']
    require(ident['sources']==s.sources() and ident['nex']==digest(a.nex) and ident['mode']=='live'
            and ident['preview'] is None,'mismatched build or view')
    a.replay,a.backend=True,ident['backend']
    specs,_,_=s.compile_job(a.nex,ident['job'])
    data=[s.actor_data(a,ident['job'],*p) for p in specs]
    require(not any(i[2] for i in data) and ident['inputs']==[content(i[0]) for i in data],'input mismatch')
    a.out.mkdir(exist_ok=False)
    metadata=[]
    for i,(doc,(mesh,fields,endpoint,side,mask),_) in enumerate(data):
        metadata.append(dict(side=doc,info=mesh.info))
        for j,x in enumerate((*fields[:3],side,mask)):
            np.save(a.out/f'{i}-{j}.npy',x,allow_pickle=False)
    files={p.name:digest(p) for p in a.out.glob('*.npy')}
    m.publish(a.out/'index.json',dict(origin=ident,inputs=metadata,files=files))
    print(digest(a.out/'index.json'))


def receive(a):
    start=time.monotonic()
    index=a.states/'index.json'
    require(not a.states.is_symlink() and digest(index)==a.sha,'untrusted transfer')
    doc=m.manifest(index)
    ident=doc['origin']
    require(ident['sources']==s.sources() and ident['mode']=='live' and ident['preview'] is None
            and ident['inputs']==[content(i['side']) for i in doc['inputs']],'stale build')
    specs,rows,cue=s.compile_job(a.nex,ident['job'])

    def open_field(i,j):
        path=a.states/f'{i}-{j}.npy'
        require(not path.is_symlink() and digest(path)==doc['files'][path.name],'modified array')
        x=np.load(path,allow_pickle=False)
        require(x.shape==(64,96,1 if j in (1,4) else 4) and x.dtype==np.float32
                and np.isfinite(x).all(),'invalid array')
        return x

    models=[]
    for i,(_,req) in enumerate(specs):
        d=doc['inputs'][i]
        mesh=Mesh(a.nex,d['info'])
        z,matte,lid,side,mask=[open_field(i,j) for j in range(5)]
        receipt=d['side']
        require(receipt['identity']['request']==req and w.fingerprint(side)==receipt['sha256']
                and w.fingerprint(mask)==receipt['identity']['mask'],'different turn')
        models.append((mesh,(z,matte,lid,None),req['yaw'],side,mask))
    a.mp4=False
    a.out.mkdir(exist_ok=False)
    prepare,tail=m.decoder(a.weights/'taesd_decoder.safetensors','cpu')
    frames=[]
    actors={}
    for k in range(280):
        role=int(rows[k,0])
        if role not in actors:
            # Keep only the active camera in memory.
            actors.clear()
            actors[role]=s.Actor(*models[role],prepare)
        frames.append(s.save_frame(a.out,k,actors,rows,'live',tail))
        if k%40==39:
            print(k+1,round(time.monotonic()-start,2),m.rss(),flush=True)
    exports=m.finish(a,cue)
    m.publish(a.out/'cpu.json',dict(input=a.sha,nex=digest(a.nex),backend='cpu',frames=frames,
              seconds=time.monotonic()-start,rss_bytes=m.rss(),**exports))


if __name__=='__main__':
    os.environ['NEX_NO_UPDATE']='1'
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('receipt','cache','nex','out','weights','states'):
        p.add_argument('--'+key,type=Path,required=key in ('nex','out'))
    p.add_argument('--sha')
    a=p.parse_args()
    if a.receipt and a.cache and not a.states:
        export(a)
    elif a.weights and a.states and a.sha and not a.receipt:
        receive(a)
    else:
        p.error('export with --receipt --cache or replay with --states --sha --weights')
