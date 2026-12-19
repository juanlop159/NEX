"""Condition a new scene on the interior of a generated actor, or run the paired free control."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

from depth_keys import load_key, publish, rss, seal
from depth_take import rgb8
from parallax import numbers
from portrait_cast import anchor, manifest
from render import HERE, Sampler, WEIGHTS, digest, vector, verified
from worker import MetalHost, TorchHost, contexts, integer, parse_job, require


def fingerprint(a):
    return hashlib.sha256(a.astype('<f4').tobytes()).hexdigest()


def matte(nex, spec):
    require(type(spec) is dict and set(spec) == {'job','outline','shift','band'}, 'scene fields')
    job = parse_job(spec['job'])
    require(job.width == job.height == 512 and job.steps <= 32 and not job.regions
            and not job.protect, '512 plain scene required')
    pts, band, shift = spec['outline'], spec['band'], spec['shift']
    require(type(pts) is list and 3 <= len(pts) <= 48 and
            all(numbers(p, [(0,512)]*2) for p in pts) and len(set(map(tuple,pts))) == len(pts),
            'distinct silhouette vertices')
    require(integer(band,8,56) and numbers(shift,[(-160,160)]*2)
            and all(integer(v,-160,160,8) for v in shift), 'band or offset')
    require(all(0 <= u+d <= 512 for p in pts for u,d in zip(p,shift)), 'clipped actor')
    args = [len(pts),band,*sum(pts,[])]
    raw = subprocess.check_output([str(nex.resolve()),'run',str(HERE/'continuity.nex'),*map(str,args)],
                                  env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=30)
    w = vector(raw.strip(),4096).astype('f').reshape(64,64,1)
    require(w.min() == 0 and w.max() == 1 and (w == 1).sum() >= 100 and
            (w == 0).sum() >= 100, 'insufficient actor or environment')
    return w


def move(field, shift):
    """Translate on the latent lattice, never wrapping the opposite edge."""
    dx,dy = (v//8 for v in shift)
    out = np.zeros_like(field)
    out[max(0,dy):64+min(dy,0),max(0,dx):64+min(dx,0)] = (
        field[max(0,-dy):64-max(dy,0),max(0,-dx):64-max(dx,0)])
    return out


def constrain(z, reference, noise, sigma, mask):
    return z*(1-mask)+(reference+noise*float(sigma))*mask


def sources(backend):
    files = ['continuity.nex','recast.py','sample.nex','worker.py','render.py','portrait_cast.py',
             'depth_keys.py','depth_take.py','sd15_mlx.py' if backend=='metal' else 'sd15_torch.py']
    return {f:digest(HERE/f) for f in files}


def scene(folder, nex, parent, actor):
    doc = manifest(folder/'scene.json')
    require(doc['version']=='nex-scene/1' and doc['actor']==parent and not doc['free']
            and doc['weights']==WEIGHTS and doc['nex']==digest(nex)
            and doc['source']==sources(doc['backend']), 'scene lineage')
    spec = doc['spec']
    mask = move(matte(nex,spec),spec['shift'])
    target = load_key(folder,dict(file='scene.f32',sha256=doc['sha256']))[0]
    locked = mask[...,0]==1
    require(doc['mask']==fingerprint(mask) and
            np.array_equal(target[locked],move(actor,spec['shift'])[locked]), 'changed interior')
    return target,mask,spec['shift']


def run(a, tmp):
    start = time.monotonic()
    spec = manifest(a.spec)
    w = matte(a.nex,spec)
    task = parse_job(spec['job'])
    task.nex = a.nex.resolve()
    before = sources(a.backend)
    binary = digest(a.nex)
    src,parent,job,origin = anchor(a.actor)
    mask = move(w,spec['shift'])
    ref = move(src,spec['shift'])
    if a.free:
        mask.fill(0)
    a.out.mkdir(parents=True,exist_ok=False)
    paths = verified(a.weights)
    ids,proof = contexts(task,a.weights/'tokenizer',tmp)
    sampler = Sampler(task,tmp)
    host = MetalHost(paths,ids) if a.backend=='metal' else TorchHost(paths,ids,a.backend)
    z = sampler.noise*float(sampler.grid[0])+ref*mask
    prev = np.zeros_like(z)
    for i,t in enumerate(sampler.times):
        eps = host.predict(z/math.hypot(1,sampler.grid[i]),0,float(t))
        z,prev = sampler.step(i,z,eps,prev)
        z = constrain(z,ref,sampler.noise,sampler.grid[i+1],mask)
    require(z.shape==(1,64,64,4) and np.isfinite(z).all(), 'invalid output')
    locked = mask[...,0]==1
    require(np.array_equal(z[0][locked],ref[locked]), 'changed interior')
    file = a.out/'scene.f32'
    seal(file,z.astype('<f4').tobytes())
    png = a.out/'scene.png'
    Image.fromarray(rgb8(host.decode(z)[0])).save(png)
    require(before==sources(a.backend) and binary==digest(a.nex) and spec==manifest(a.spec)
            and parent==anchor(a.actor)[1], 'inputs changed')
    doc = dict(version='nex-scene/1',spec=spec,free=a.free,backend=a.backend,actor=parent,
               actor_job=job,origin=origin,mask=fingerprint(mask),locked=int(locked.sum()),
               noise=fingerprint(sampler.noise),source=before,nex=binary,weights=WEIGHTS,
               tokenization=proof,unet=task.steps,sha256=digest(file),png=digest(png),
               elapsed_s=time.monotonic()-start,rss_bytes=rss(),host=host.stats())
    publish(a.out/'scene.json',doc)
    print(doc['png'],doc['elapsed_s'],doc['rss_bytes'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('weights','actor','spec','nex','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--backend',required=True,choices=('cpu','cuda','metal'))
    p.add_argument('--free',action='store_true',help='paired control with no actor constraint')
    args = p.parse_args()
    require(__debug__ and not args.out.exists() and not args.out.is_symlink(), 'fresh directory and assertions required')
    os.environ['NEX_NO_UPDATE']='1'
    with tempfile.TemporaryDirectory(prefix='nex-scene-') as tmp:
        run(args,Path(tmp))
