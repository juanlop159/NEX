"""Sample a mouth performance inside one earlier wide take. Never modify its eyes."""
import argparse
import math
from pathlib import Path
import tempfile
import subprocess
import time
import os

import numpy as np
from PIL import Image

from wide import HERE, versions
from articulation import interpolate
from render import vector
from depth_keys import publish, seal, rss
from depth_take import rgb8
from parallax import smooth
from portrait_cast import manifest
from recast import constrain, fingerprint
from render import Sampler, WEIGHTS, digest, verified
from worker import MetalHost, TorchHost, contexts, require, parse_job


def load(folder,stem,doc):
    file = folder/(stem+'.f32')
    require(not file.is_symlink() and file.stat().st_size==98304 and digest(file)==doc['sha256']
            and digest(folder/(stem+'.png'))==doc['png'],'changed panorama')
    z = np.fromfile(file,dtype='<f4').reshape(64,96,4)
    require(np.isfinite(z).all(),'nonfinite latent')
    return z


def aperture(rig):
    u,v,r,theta = rig['mouth']
    y,x = np.indices((64,64),dtype='f')*8+4
    c,s = np.cos(theta),np.sin(theta)
    h = ((x-u)*c+(y-v)*s)/r
    k = ((y-v)*c-(x-u)*s)/r
    weight = smooth((1.75-(h/1.17)**2-((k+.047)/.65)**2)/1.08)
    require(0<weight.sum()<320 and not np.any(weight[y<max(e[1] for e in rig['eyes'])+16]),
            'invalid mouth support')
    return weight[...,None]


def lift(nex,rig,base):
    buf = subprocess.check_output([str(nex.resolve()),'run',str(HERE/'lift.nex'),
                                   *map(str,rig['mouth'])],timeout=30)
    uv = vector(buf.strip(),8192).astype('f').reshape(64,64,2)
    return interpolate(base,uv[...,0],uv[...,1])


def task(seed):
    return dict(prompt='a gentle warm smile, turned up corners of the mouth, lips together, smiling with lips closed, closeup portrait photo, natural skin texture, cinematic film',
                negative='teeth, tongue, open mouth, laughing, makeup, lipstick, shouting, duplicate lips, angry, frown, cartoon, blurry',
                width=512,height=512,steps=16,seed=seed,regions=[],guidance=5.8)


def run(a,tmp):
    start = time.monotonic()
    require(__debug__ and not a.out.exists() and not a.out.is_symlink(), 'fresh output required')
    file = a.plate/'plate.json'
    key = digest(file)
    doc = manifest(file)
    require(doc['source']==versions() and doc['nex']==digest(a.nex) and doc['weights']==WEIGHTS,
            'unexpected base plate')
    wide = load(a.plate,'plate',doc)
    i = doc['info']['offset']
    base = wide[:,i:i+64].copy()
    mask = aperture(doc['info']['fit']['rig'])
    job = task(a.seed)
    spec = parse_job(job)
    spec.nex = a.nex.resolve()
    ids,proof = contexts(spec,a.weights/'tokenizer',tmp)
    paths = verified(a.weights)
    backend = doc['backend']
    host = MetalHost(paths,ids) if backend=='metal' else TorchHost(paths,ids,backend)
    sampler = Sampler(spec,tmp)
    goal = lift(a.nex,doc['info']['fit']['rig'],base) if a.start else base
    x = goal+sampler.noise*float(sampler.grid[a.start])
    prev = np.zeros_like(x)
    for n in range(a.start,len(sampler.times)):
        t = sampler.times[n]
        eps = host.predict(x/math.hypot(1,sampler.grid[n]),0,float(t))
        if n==a.start and n:
            _,prev = sampler.step(n,x,eps,prev)
        x,prev = sampler.step(n,x,eps,prev)
        x = constrain(x,base+mask*(goal-base),sampler.noise,sampler.grid[n+1],1-mask)
    require(np.isfinite(x).all() and not np.any((x[0]!=base)[mask[...,0]==0]),'escaped smile')
    wide[:,i:i+64] = x[0]
    a.out.mkdir(parents=True)
    seal(a.out/'smile.f32',wide.astype('<f4').tobytes())
    Image.fromarray(rgb8(host.decode(wide[None])[0])).save(a.out/'smile.png')
    require(digest(file)==key,'base changed')
    publish(a.out/'smile.json',dict(version='nex-response/1',job=job,parent=key,backend=backend,
        weights=WEIGHTS,source=digest(Path(__file__)),nex=doc['nex'],start=a.start,program=digest(HERE/'lift.nex'),
        unet=job['steps']-a.start,tokenization=proof,
        mask=fingerprint(mask),host=host.stats(),rss_bytes=rss(),seconds=time.monotonic()-start,
        sha256=digest(a.out/'smile.f32'),png=digest(a.out/'smile.png')))
    print(a.seed,round(time.monotonic()-start,2),fingerprint(wide))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('nex','plate','weights','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seed',required=True,type=int)
    p.add_argument('--start',type=int,default=10,choices=(0,8,10,12))
    a = p.parse_args()
    os.environ['NEX_NO_UPDATE']='1'
    with tempfile.TemporaryDirectory() as d:
        run(a,Path(d))
