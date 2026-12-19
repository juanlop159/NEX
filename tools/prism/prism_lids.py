"""Rebuild registered closed eyelids against the corrected neural portrait."""
import math
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from material import (w,m,content,digest,require,load_key,smooth,parse_job)
from production import lids

STEPS=18


def stencil(spec):
    y,x=np.indices((64,64),dtype='f')*8+4
    dist=np.minimum.reduce([((x-u)/rx)**2+((y-v)/ry)**2 for u,v,rx,ry in spec['eyes']])
    return smooth((1.8-dist)/1.1)[...,None]


def recipe(a,info,source):
    pose=lids(info['fit']['rig'],'',3)
    pose['eyes']=info['lids']['eyes']
    require(pose['closed']['steps']==STEPS,'changed blink cost')
    return dict(version='nex-prism-lids/1',actor=source,script=digest(Path(__file__)),
                pose=pose,nex=digest(a.nex),weights=w.WEIGHTS,backend=a.backend)


def generate(a,dest,z,spec,mask):
    start=time.monotonic()
    job=parse_job(spec['pose']['closed'])
    job.nex=a.nex.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        ids,proof=w.contexts(job,a.weights/'tokenizer',tmp)
        files=w.verified(a.weights)
        host=w.MetalHost(files,ids) if a.backend=='metal' else w.TorchHost(files,ids,a.backend)
        sampler=w.Sampler(job,tmp)
        latent=z[None]+sampler.noise*float(sampler.grid[0])
        prev=np.zeros_like(latent)
        for i,t in enumerate(sampler.times):
            eps=host.predict(latent/math.hypot(1,sampler.grid[i]),0,float(t))
            latent,prev=sampler.step(i,latent,eps,prev)
            original=z[None]+sampler.noise*float(sampler.grid[i+1])
            latent=latent*mask+(1-mask)*original
        require(np.isfinite(latent).all(),'nonfinite blink')
        pixels=w.rgb8(host.decode(latent)[0])
    dest.mkdir(exist_ok=False)
    m.seal(dest/'closed.f32',latent.astype('<f4').tobytes())
    Image.fromarray(pixels).save(dest/'closed.png')
    m.publish(dest/'closed.json',dict(identity=spec,proof=proof,host=host.stats(),rss=m.rss(),
                unet=STEPS,seconds=time.monotonic()-start,sha256=digest(dest/'closed.f32'),
                png=digest(dest/'closed.png')))


def paths(cache,spec):
    return cache/('prism-lids-'+content(spec)[:24])


def blink(a,info,source,z,allowed):
    spec=recipe(a,info,source)
    mask=stencil(spec['pose'])
    dest=paths(a.cache,spec)
    require(not dest.is_symlink(),'linked eyelids')
    cold=not dest.exists()
    if cold:
        require(not a.resume and allowed>=STEPS,'missing closed eyes or insufficient steps')
        generate(a,dest,z,spec,mask)
    path=dest/'closed.json'
    doc=m.manifest(path)
    require(doc['identity']==spec and doc['unet']==STEPS and not (dest/'closed.png').is_symlink()
            and doc['png']==digest(dest/'closed.png'),'changed pose')
    shut=load_key(dest,dict(file='closed.f32',sha256=doc['sha256']))[0]
    require(np.array_equal(z[mask[...,0]==0],shut[mask[...,0]==0])
            and not np.array_equal(z,shut),'invalid blink support')
    return shut,digest(path),STEPS if cold else 0
