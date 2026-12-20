"""One optional neutral mouth from the verified latent of a smiling actor."""
import hashlib
import math
from pathlib import Path
import runpy
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

from performance import HERE,ROOT
from depth_keys import publish,rss,seal
from depth_take import rgb8
from portrait_cast import anchor,manifest
from recast import constrain,fingerprint,sources
from render import Sampler,WEIGHTS,digest,vector,verified
from worker import MetalHost,TorchHost,contexts,parse_job,require

BUDGET=16
MASK=HERE/'aperture.nex'
CLOCK=HERE/'release_lips.nex'
FILES=('rest.f32','rest.png','result.json')


def job(seed):
    return dict(width=512,height=512,regions=[],seed=seed,guidance=6.,steps=BUDGET,
        prompt='natural color photograph of an adult, mouth closed, lips pressed together, natural muted red lips, serious expression, natural skin texture, 85mm portrait',
        negative='smiling, laughing, teeth, grin, open mouth, tongue, glossy lipstick, makeup, neon, blurry, plastic, distorted lips, monochrome, cartoon')


def mask(exe,mouth,mode='run'):
    data=subprocess.check_output([exe,mode,MASK,*map(str,mouth)],timeout=20)
    w=vector(data.strip(),4096).astype('f').reshape(64,64,1)
    require(w.max()==1 and w.min()==0 and np.all((w>=0)&(w<=1)),'invalid aperture')
    return w


def signature(exe,backend):
    return dict(nex=digest(exe),network=sources(backend),mask=digest(MASK),
                host=digest(HERE/'counterpose.py'),inspection=digest(ROOT/'actua'))


def band(file,mouth):
    inspect=runpy.run_path(str(ROOT/'actua'))['mouth_band']
    with Image.open(file,formats=['PNG']) as img:
        require(img.mode=='RGB' and img.size==(512,512),'invalid portrait')
        return inspect(np.asarray(img),mouth)


def request(exe,actor,face,seed):
    ref,parent,_,backend=anchor(actor)
    mouth=face['rig']['mouth']
    weights=mask(exe,mouth)
    spec=job(seed)
    parse_job(spec)
    require(face['subject']==digest(actor/'subject.png'),'actor image changed')
    require(band(actor/'subject.png',mouth),'no broad pale band in the registered mouth')
    identity=dict(version='nex-counterpose/1',parent=parent,portrait=face['subject'],mouth=mouth,
                  mask=fingerprint(weights),job=spec,backend=backend,weights=WEIGHTS,
                  programs=signature(exe,backend))
    return identity,weights,ref


def generate(a,actor,face,out):
    start=time.monotonic()
    info,w,ref=request(a.nex,actor,face,a.seed)
    require(info['backend']==a.backend and a.budget==BUDGET,'wrong renderer or budget')
    task=parse_job(info['job'])
    task.nex=a.nex
    paths=verified(a.weights)
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        ids,proof=contexts(task,a.weights/'tokenizer',tmp)
        sampler=Sampler(task,tmp)
        host=MetalHost(paths,ids) if a.backend=='metal' else TorchHost(paths,ids,a.backend)
        keep=1-w
        z=sampler.noise*float(sampler.grid[0])+ref*keep
        prev=np.zeros_like(z)
        for i,t in enumerate(sampler.times):
            eps=host.predict(z/math.hypot(1,sampler.grid[i]),0,float(t))
            z,prev=sampler.step(i,z,eps,prev)
            z=constrain(z,ref,sampler.noise,sampler.grid[i+1],keep)
        require(np.isfinite(z).all() and np.array_equal(z[0][w[...,0]==0],ref[w[...,0]==0]),
                'latent outside mouth changed')
        rgb=host.decode(z)[0]
        require(np.isfinite(rgb).all() and rgb.shape==(512,512,3),'invalid decoder output')
        seal(out/'rest.f32',z.astype('<f4').tobytes())
        Image.fromarray(rgb8(rgb)).save(out/'rest.png')
        accepted=not band(out/'rest.png',info['mouth'])
        require(info==request(a.nex,actor,face,a.seed)[0],'source changed')
        report=dict(request=info,unet=len(sampler.times),noise=fingerprint(sampler.noise),
                    sha256=digest(out/'rest.f32'),image=digest(out/'rest.png'),
                    review=not accepted,tokenization=proof,host=host.stats(),
                    rss_bytes=rss(),seconds=time.monotonic()-start)
        publish(out/'result.json',report)
        return dict(unet=report['unet'],review=report['review'],image=report['image'])


def load(exe,folder,actor,face):
    require(folder.is_dir() and not folder.is_symlink() and all((folder/k).is_file() and
            not (folder/k).is_symlink() for k in FILES),'expected a regular mouth key')
    doc=manifest(folder/'result.json')
    info,w,ref=request(exe,actor,face,doc['request']['job']['seed'])
    require(info==doc['request'] and doc['unet']==BUDGET and doc['review'] is False,
            'different actor, renderer or rejected mouth')
    require(digest(folder/'rest.png')==doc['image'] and not band(folder/'rest.png',info['mouth']),
            'changed or unclosed mouth')
    src=folder/'rest.f32'
    require(src.stat().st_size==65536 and digest(src)==doc['sha256'],'different mouth state')
    z=np.fromfile(src,dtype='<f4').reshape(64,64,4)
    keep=w[...,0]==0
    require(np.isfinite(z).all() and np.array_equal(z[keep],ref[keep]),'mouth key changed outside mask')
    return z,digest(folder/'result.json')
