"""A single diffusion field with two registered, independently blinkable actors."""
import argparse
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'encounter'))
import movie as m
import wide as w
from agent.edge import contour
from sets import plate
from render import digest, vector, WEIGHTS
from worker import require, integer, parse_job
from direction import content
from depth_keys import publish, seal, rss

ROOMS={
    'taxi':('night photograph inside a taxi, dark back seat, rain on the rear window, '
            'distant defocused neon traffic lights, reflections on black leather, cinematic film',7419),
    'jazz':('intimate jazz club at night, amber pendant lamps, dark red velvet curtains, '
            'polished wood booth, out of focus stage lights, cinematic photography',3839)
}


def sources():
    return dict(base=content(m.sources()),edge=digest(m.HERE/'agent/edge.py'),
                layout=digest(HERE/'layout.nex'),plate=digest(Path(__file__)))


def specification(pair,room,variant=0,spacing=188,cast=m.DEFAULT):
    require(type(pair) is list and len(pair)==2 and all(isinstance(n,str) and
            re.fullmatch('[a-z][a-z0-9]{0,23}',n) for n in pair) and pair[0]!=pair[1],'two distinct actors')
    require(type(room) is str and room in ROOMS and integer(variant,0,5)
            and integer(spacing,168,207),'room or seating')
    prompt,seed=ROOMS[room]
    roles=[plate(name,side,cast=cast)['role'] for name,side in zip(pair,(1,-1))]
    for r in roles:
        require(integer(r['attempts'],1,4) and integer(r['blink'],1,4) and
                integer(r['seed'],1,2147483646) and type(r['text']) is str
                and r['text'].isascii() and 1<=len(r['text'])<=98,'actor parameters')
    job=dict(width=768,height=512,steps=20,regions=[],seed=seed+173*variant,guidance=5.5,prompt=prompt,
             negative='people, face, hands, text, illustration, watermark, sunny day, sharp background, border')
    parse_job(job)
    return dict(version='nex-duet-set/1',room=room,roles=roles,job=job,spacing=spacing)


def place(nex,rigs,spacing):
    args=[]
    for rig in rigs:
        a,b=rig['eyes']
        args.extend([.5*(a[0]+b[0]),.5*(a[1]+b[1]),b[0]-a[0]])
    data=subprocess.check_output([str(nex.resolve()),'run',str(HERE/'layout.nex'),
                                  *map(str,args),str(spacing)],timeout=30).splitlines()
    require(len(data)==3,'layout')
    indices=[vector(row,2) for row in data[:2]]
    require(all((v==np.round(v)).all() for v in indices),'grid offsets')
    centers=[list(map(int,p)) for p in indices]
    band=vector(data[-1],96).astype('f')
    require(np.array_equal(band,band[::-1]) and np.all((0<=band)&(band<=1)),'seating overlap')
    return centers,band


def insert(src,offset):
    x,y=offset
    require(src.shape[:2]==(64,64) and -64<x<96 and -64<y<64,'grid extent')
    z=np.zeros((64,96,src.shape[2]),dtype='f')
    u,v=max(x,0),max(y,0)
    r,b=min(96,64+x),min(64,64+y)
    z[v:b,u:r]=src[v-y:b-y,u-x:r-x]
    return z


def slot(a,spec,role):
    assets=a.cache/role['name']
    require(not a.cache.is_symlink() and not assets.is_symlink(),'linked cast')
    sub=SimpleNamespace(assets=assets,nex=a.nex,backend=a.backend,weights=a.weights,log=[],
                        spec=dict(job=spec['job'],role=role),replay=a.replay)
    info,opened,mask,closed=w.setup(sub)
    col=info['offset']
    values=[p[:,col:col+64] for p in (opened,mask,closed)]
    if role['name']=='luz':
        step=sub.log[-2]['stage']
        require(re.fullmatch('[0-3]/(actor|refine)',step),'portrait path')
        with Image.open(assets/step/'subject.png') as im:
            info['support']=contour(np.asarray(im),info)
        values[1]=w.matte(a.nex,info['support'])
    info.update(offset=0,receipts=[x['receipt'] for x in sub.log])
    return info,values,sub.log


def bind(nex,slots,spacing):
    rigs=[item[0]['fit']['rig'] for item in slots]
    positions,band=place(nex,rigs,spacing)
    people=[]
    target=np.zeros((64,96,4),'f')
    total=np.zeros((64,96,1),'f')
    for i,((info,(face,hold,lids),log),offset,rig) in enumerate(zip(slots,positions,rigs)):
        x,y=offset
        require(np.isfinite(face).all() and np.isfinite(lids).all(),'invalid actor')
        mask=insert(hold,offset)*band[None,:,None]
        if i==0:
            mask[:,48:]=0
        else:
            mask[:,:48]=0
        ref=insert(face,offset)
        alt=insert(lids,offset)
        change=alt!=ref
        require(change.sum()==(face!=lids).sum()>0 and not change[mask[...,0]<1].any(),'exposed lid')
        for u,v,r,*_ in rig['eyes']+[rig['mouth']]:
            for h in (u-r,u,u+r):
                cx,cy=int(h//8)+x,int(v//8)+y
                require(0<=cx<96 and 0<=cy<64 and mask[cy,cx,0]==1,'feature outside hold')
        target[mask[...,0]>0]=ref[mask[...,0]>0]
        total+=mask
        people.append(dict(info=info,offset=offset,mask=mask,local=hold,closed=alt,change=change,
                           locked=int((mask==1).sum()),log=log))
    require(np.max(total)==1 and not (people[0]['mask']*people[1]['mask']).any(),'mask collision')
    return people,target,total


def describe(people):
    return [dict(info=p['info'],offset=p['offset'],locked=p['locked'],mask=w.fingerprint(p['mask']),
                 local=w.fingerprint(p['local'])) for p in people]


def draw(a,tmp,spec,ref,mask):
    job=parse_job(spec['job'])
    job.nex=a.nex.resolve()
    paths=w.verified(a.weights)
    ids,proof=w.contexts(job,a.weights/'tokenizer',tmp)
    host=w.MetalHost(paths,ids) if a.backend=='metal' else w.TorchHost(paths,ids,a.backend)
    sampler=w.Sampler(job,tmp)
    x=sampler.noise*float(sampler.grid[0])+ref*mask
    prev=np.zeros_like(x)
    for i,t in enumerate(sampler.times):
        eps=host.predict(x/math.hypot(1,sampler.grid[i]),0,float(t))
        x,prev=sampler.step(i,x,eps,prev)
        x=w.constrain(x,ref,sampler.noise,sampler.grid[i+1],mask)
    lock=mask[...,0]==1
    require(x.shape==(1,64,96,4) and np.isfinite(x).all() and np.array_equal(
            x[0][lock],ref[lock]),'actor changed')
    return x[0],w.rgb8(host.decode(x)[0]),proof,host.stats(),w.fingerprint(sampler.noise)


def run(a,spec):
    os.environ['NEX_NO_UPDATE']='1'
    start=time.monotonic()
    require(__debug__ and not a.out.exists() and not a.out.is_symlink(),'new set required')
    code,nex=sources(),digest(a.nex)
    if a.free:
        people,ref,mask=[],np.zeros((64,96,4),'f'),np.zeros((64,96,1),'f')
    else:
        people,ref,mask=bind(a.nex,[slot(a,spec,r) for r in spec['roles']],spec['spacing'])
    with tempfile.TemporaryDirectory() as tmp:
        z,image,tokens,host,noise=draw(a,Path(tmp),spec,ref,mask)
    require(code==sources() and nex==digest(a.nex),'changed code')
    logs=[p['log'] for p in people]
    a.out.mkdir(parents=True)
    seal(a.out/'plate.f32',z.astype('<f4').tobytes())
    Image.fromarray(image).save(a.out/'plate.png')
    receipt=dict(spec=spec,source=code,backend=a.backend,nex=nex,noise=noise,host=host,free=a.free,
                 people=describe(people),anchor=w.fingerprint(ref),mask=w.fingerprint(mask),tokens=tokens,
                 weights=WEIGHTS,sha256=digest(a.out/'plate.f32'),png=digest(a.out/'plate.png'),
                 unet=spec['job']['steps']+sum(e['unet'] for events in logs for e in events if not e['cached']),
                 stages=logs,seconds=time.monotonic()-start,rss=rss())
    publish(a.out/'plate.json',receipt)
    print(a.out.name,round(receipt['seconds'],2),receipt['unet'],host,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','nex','out','spec','weights'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--backend',choices=['metal','cpu','cuda'],required=True)
    p.add_argument('--replay',action='store_true',help='use existing subjects while generating a fresh set')
    p.add_argument('--free',action='store_true')
    a=p.parse_args()
    data=m.manifest(a.spec)
    cast=[[r[k] for k in ('name','seed','text','blink','attempts')] for r in data['roles']]
    require(data==specification([x[0] for x in cast],data['room'],
            (data['job']['seed']-ROOMS[data['room']][1])//173,data['spacing'],cast),'noncanonical set')
    run(a,data)
