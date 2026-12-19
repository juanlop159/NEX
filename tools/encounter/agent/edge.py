"""Opt-in silhouette test for dark curls and warm clothing against a cool, plain portrait backdrop."""
import argparse
import math
import os
import tempfile
from pathlib import Path
import re
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import movie as m
import wide as w
from worker import require


def contour(rgb,info):
    # Refuse photos without a cool ground visible on both sides of the crown.
    require(rgb.shape==(512,512,3),'square RGB source')
    light=rgb[...,2].astype('f')-rgb[...,0].astype('f')
    sides=[float(np.median(block)) for block in (light[:60,:36],light[:60,-36:])]
    require(min(sides)>35,'cool ground required')
    limit=min(sides)*.34
    first,last=info['fit']['rig']['eyes']
    width=last[0]-first[0]
    center=(last[0]+first[0])*.5
    mask=light<limit
    left,right=[],[]
    for y in np.linspace(0,512,24):
        area=mask[max(0,int(y)-7):int(y)+8]
        # Follow the envelope of curls, keeping a margin away from color spill.
        u=np.flatnonzero(area.mean(0)>.6)
        require(len(u)>.55*width and u[0]<center<u[-1],'broken silhouette')
        margin=.135*width
        a,b=u[0]+margin,u[-1]+1-margin
        require(a<center<b and b-a>.68*width,'narrow silhouette')
        left.append([round(float(a),2),round(float(y),2)])
        right.append([round(float(b),2),round(float(y),2)])
    return dict(info['support'],outline=left+right[::-1],band=24)


def sample(a,tmp,spec,actor,mask):
    job=w.parse_job(spec['job'])
    job.nex=a.nex.resolve()
    weights=w.verified(a.weights)
    ids,tokens=w.contexts(job,a.weights/'tokenizer',tmp)
    host=w.MetalHost(weights,ids) if a.backend=='metal' else w.TorchHost(weights,ids,a.backend)
    sampler=w.Sampler(job,tmp)
    x=sampler.noise*float(sampler.grid[0])+actor*mask
    prev=np.zeros_like(x)
    for i,t in enumerate(sampler.times):
        pred=host.predict(x/math.hypot(1,sampler.grid[i]),0,float(t))
        x,prev=sampler.step(i,x,pred,prev)
        x=w.constrain(x,actor,sampler.noise,sampler.grid[i+1],mask)
    locked=mask[...,0]==1
    require(x.shape==(1,64,96,4) and np.isfinite(x).all() and
            np.array_equal(x[0][locked],actor[locked]),'changed held actor')
    return x[0],w.rgb8(host.decode(x)[0]),tokens,host.stats()


def run(a):
    start=time.monotonic()
    require(__debug__ and not a.out.exists() and not a.out.is_symlink(),'fresh output required')
    require(a.cache.resolve() not in a.out.resolve().parents,'separate output')
    identity=m.manifest(a.receipt)['identity']
    require(identity['sources']==m.sources() and identity['nex']==m.digest(a.nex)
            and identity['mode']=='clean','different build or mode')
    a.backend=identity['backend']
    a.replay,a.steps,a.mode=True,0,'clean'
    job=identity['job']
    specs,cam,l,r,cue=m.compile_score(a.nex,job)
    spec=specs[a.role]
    plate,assets=m.paths(a.cache,spec)
    meta,(base,old,closed,_)=m.verified_plate(a,spec)
    require(m.content(meta)==identity['inputs'][a.role],'other parent')
    info=meta['info']
    stage=m.manifest(plate/'plate.json')['stages'][-2]['stage']
    require(re.fullmatch('[0-3]/(actor|refine)',stage),'unexpected actor path')
    subject=assets/stage
    field,source,_,_=w.anchor(subject)
    require(source==info['actor'],'other actor')
    actor=w.pad(field,info['offset'])
    with Image.open(subject/'subject.png') as im:
        support=contour(np.asarray(im),info)
    local=w.matte(a.nex,support)
    mask=w.pad(local,info['offset'])
    changed=closed!=base
    require(not changed[mask[...,0]<1].any(),'exposed lid')
    rig=info['fit']['rig']
    for x,y,radius,*_ in rig['eyes']+[rig['mouth']]:
        require(all(local[int(y//8),int(u//8),0]==1 for u in (x-radius,x,x+radius)),'exposed face')
    code=m.digest(Path(__file__))
    ticks=sorted(set(a.preview))
    require(all(0<=k<280 and cam[k,1]==a.role for k in ticks),'choose frames with the same role')
    with tempfile.TemporaryDirectory() as d:
        z,picture,tokens,host=sample(a,Path(d),spec,actor,mask)
    a.out.mkdir(parents=True)
    Image.fromarray(picture).save(a.out/'plate.png')
    m.seal(a.out/'plate.f32',z.astype('<f4').tobytes())
    prepare,decode=m.decoder(a.weights/'taesd_decoder.safetensors',a.backend)
    models={a.role:m.Frame(meta,(z,mask,np.where(changed,closed,z),None),prepare)}
    rain=m.shower(a.nex,280,.46) if job['rain'] else None
    clock=(job,specs,cam,(None,l,r),cue)
    frames=[m.shot_frame(a,k,clock,models,rain,decode) for k in ticks]
    require(code==m.digest(Path(__file__)) and m.sources()==identity['sources'],'source changed')
    result=dict(parent=meta['plate'],role=a.role,source=code,actor=source,weights=w.WEIGHTS,
                nex=identity['nex'],backend=a.backend,support=support,mask=w.fingerprint(mask),
                locked=int((mask==1).sum()),original=int((old==1).sum()),job=spec['job'],
                tokens=tokens,host=host,unet=spec['job']['steps'],png=m.digest(a.out/'plate.png'),
                sha256=m.digest(a.out/'plate.f32'),seconds=time.monotonic()-start,rss=m.rss(),frames=frames)
    m.publish(a.out/'result.json',result)
    print(result['locked'],result['original'],round(result['seconds'],2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('receipt','out','cache','nex','weights'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--role',type=int,choices=(1,2),required=True)
    p.add_argument('--preview',nargs='+',type=int,required=True)
    a=p.parse_args()
    os.environ['NEX_NO_UPDATE']='1'
    run(a)
