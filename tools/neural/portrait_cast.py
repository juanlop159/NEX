"""Generate a single subject latent or a registered eyelid counterpose from noise."""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from PIL import Image

from depth_keys import diffusion,load_key,publish,rss,seal
from depth_take import rgb8
from eyepose import read
from parallax import smooth
from render import HERE,Sampler,WEIGHTS,digest,verified
from worker import MetalHost,TorchHost,contexts,parse_job,require


def manifest(path):
    require(not path.is_symlink() and path.stat().st_size<2**20,'invalid receipt')
    return json.loads(path.read_bytes())


def anchor(folder):
    if (folder/'keys.json').exists():
        file = folder/'keys.json'
        d = manifest(file)
        ident = d['identity']
        require(ident['version']=='nex-depth-keys/1' and ident['weights']==WEIGHTS,'unverified keys')
        item = d['records'][1]
        require(item['file']=='subject.f32' and item['tick']==0,'expected neutral subject')
        job = ident['job']['subject']
    else:
        file = folder/'actor.json'
        ident = manifest(file)
        require(ident['version']=='nex-actor/1' and ident['weights']==WEIGHTS,'unverified actor')
        job = ident['job']
        item = dict(file='subject.f32',sha256=ident['sha256'])
    a = parse_job(job)
    require(a.width==a.height==512 and not a.regions,'expected 512 actor')
    return load_key(folder,item)[0],digest(file),job,ident['backend']


def run(a,tmp):
    begin = time.monotonic()
    base = None
    if a.actor:
        subject,base,_,_ = anchor(a.actor)
        spec = read(a.job)
        job = spec['closed']
    else:
        job = spec = manifest(a.job)
    task = parse_job(job)
    require(task.width==task.height==512 and not task.regions and task.steps<=32,'plain portrait required')
    task.nex = a.nex.resolve()
    a.out.mkdir(parents=True,exist_ok=False)
    paths = verified(a.weights)
    ids,proof = contexts(task,a.weights/'tokenizer',tmp)
    sampler = Sampler(task,tmp)
    host = MetalHost(paths,ids) if a.backend=='metal' else TorchHost(paths,ids,a.backend)
    if base is None:
        z = diffusion(host,sampler,0,0)
    else:
        y,x = np.indices((64,64),dtype='f')*8+4
        dist = np.minimum.reduce([((x-u)/rx)**2+((y-v)/ry)**2 for u,v,rx,ry in spec['eyes']])
        mask = smooth((1.8-dist)/1.1)[None,...,None]
        z = subject[None]+sampler.noise*float(sampler.grid[0])
        prev = np.zeros_like(z)
        for i,t in enumerate(sampler.times):
            eps = host.predict(z/math.hypot(1,sampler.grid[i]),0,float(t))
            z,prev = sampler.step(i,z,eps,prev)
            z = z*mask+(1-mask)*(subject[None]+sampler.noise*float(sampler.grid[i+1]))
        require(np.array_equal(z[mask[...,0]==0],subject[None][mask[...,0]==0]),'escaped eyelid support')
    require(z.shape==(1,64,64,4) and np.isfinite(z).all(),'invalid subject')
    stem = 'closed' if base else 'subject'
    file = a.out/(stem+'.f32')
    seal(file,z.astype('<f4').tobytes())
    img = a.out/(stem+'.png')
    Image.fromarray(rgb8(host.decode(z)[0])).save(img)
    receipt = dict(version='nex-eyes/1' if base else 'nex-actor/1',backend=a.backend,job=spec,
        keys_sha256=base,nex_sha256=digest(a.nex),source_sha256=digest(HERE/'portrait_cast.py'),
        weights=WEIGHTS,tokenization=proof,sha256=digest(file),image_sha256=digest(img),
        seconds=time.monotonic()-begin,unet=task.steps,rss_bytes=rss(),host=host.stats())
    publish(a.out/('pose.json' if base else 'actor.json'),receipt)
    print(stem,receipt['seconds'],receipt['sha256'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('weights','nex','job','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--backend',required=True,choices=('metal','cpu','cuda'))
    p.add_argument('--actor',type=Path)
    args = p.parse_args()
    if not __debug__:
        p.error('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    with tempfile.TemporaryDirectory(prefix='nex-cast-') as tmp:
        run(args,Path(tmp))
