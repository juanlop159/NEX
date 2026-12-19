"""Move a private Duet performance to a headless CPU with just the checked decoder."""
import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/duet'))
import scene as s
from plate import m, require, w, digest, content, publish


def export(a):
    origin=m.manifest(a.receipt)['identity']
    require(origin['sources']==s.sources() and origin['nex']==digest(a.nex) and
            origin['mode']=='live' and origin['preview'] is None,'different build or take')
    a.replay,a.backend=True,origin['backend']
    spec,_,_=s.score(a.nex,origin['job'])
    (people,z,lids),doc,steps=s.obtain(a,spec)
    require(steps==0 and content(doc)==origin['inputs'],'changed plate')
    a.out.mkdir(exist_ok=False)
    for name,x in zip(('plate','lids','first','second'),(z,lids,people[0]['local'],people[1]['local'])):
        np.save(a.out/(name+'.npy'),x,allow_pickle=False)
    files={p.name:digest(p) for p in a.out.iterdir() if p.suffix=='.npy'}
    publish(a.out/'index.json',dict(origin=origin,plate=doc,files=files))
    print(digest(a.out/'index.json'))


def receive(a):
    start=time.monotonic()
    path=a.states/'index.json'
    require(digest(path)==a.sha,'untrusted index')
    index=m.manifest(path)
    ident,doc=index['origin'],index['plate']
    require(ident['sources']==s.sources() and ident['inputs']==content(doc) and
            ident['mode']=='live' and ident['preview'] is None,'stale receipt')
    spec,controls,cue=s.score(a.nex,ident['job'])
    require(spec==doc['spec'] and len(doc['people'])==2,'different actors')
    def read(name,shape):
        p=a.states/(name+'.npy')
        require(not p.is_symlink() and digest(p)==index['files'][p.name],'changed state')
        value=np.load(p,allow_pickle=False)
        require(value.shape==shape and value.dtype==np.float32 and np.isfinite(value).all(),'invalid state')
        return value
    z,lids=(read(n,(64,96,4)) for n in ('plate','lids'))
    require(w.fingerprint(z)==doc['sha256'],'wrong source field')
    people=[]
    for person,name in zip(doc['people'],('first','second')):
        mask=read(name,(64,64,1))
        require(w.fingerprint(mask)==person['local'],'wrong matte')
        people.append(dict(person,local=mask))
    prepare,tail=m.decoder(a.weights/'taesd_decoder.safetensors','cpu')
    stage=s.Stage(people,z,lids,prepare,spec['room']=='jazz')
    a.mp4=False
    a.out.mkdir(exist_ok=False)
    frames=[]
    for k in range(160):
        frames.append(s.frame(a.out,k,stage,controls,'live',tail))
        if k%40==39:
            print(k+1,round(time.monotonic()-start,2),flush=True)
    result=s.finish(a,cue)
    publish(a.out/'cpu.json',dict(input=a.sha,nex=digest(a.nex),seconds=time.monotonic()-start,
            rss_bytes=m.rss(),backend='cpu',frames=frames,**result))


if __name__=='__main__':
    os.environ['NEX_NO_UPDATE']='1'
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('receipt','nex','set','cache','weights','states','out'):
        p.add_argument('--'+name,type=Path,required=name in ('nex','out'))
    p.add_argument('--sha')
    args=p.parse_args()
    if args.receipt and args.cache and args.set and not args.states:
        export(args)
    elif args.states and args.sha and args.weights and not args.receipt:
        receive(args)
    else:
        p.error('export with --receipt --set --cache or replay with --states --sha --weights')
