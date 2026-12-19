"""Counterfactual closed eyes for a calibrated shot. Inspect before use."""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from PIL import Image

from depth_keys import publish,seal,rss
from depth_take import rgb8
from parallax import numbers,smooth
from render import HERE,Sampler,digest,verified
from train_latent import sequence
from worker import MetalHost,TorchHost,contexts,parse_job,require


def read(path):
    require(path.stat().st_size<=4096,'oversized eye spec')
    spec = json.loads(path.read_bytes())
    require(set(spec)=={'eyes','closed','peaks'} and len(spec['eyes'])==2,'eye spec')
    for e in spec['eyes']:
        require(numbers(e,[(80,432),(48,464),(16,80),(12,48)]),'invalid orbit')
    a,b = spec['eyes']
    require(a[0]+a[2]<b[0]-b[2],'overlapping eyes')
    peaks = spec['peaks']
    require(type(peaks) is list and 1<=len(peaks)<=5 and all(type(i) is int for i in peaks)
            and all(j-i>=12 for i,j in zip(peaks,peaks[1:])),'overlapping blinks')
    job = parse_job(spec['closed'])
    require(job.width==512 and job.height==512 and not job.regions and job.steps<=24,'invalid closed job')
    return spec


def generate(args,tmp):
    begin = time.monotonic()
    seq = sequence(args.keys,args.nex)
    spec = read(args.spec)
    a = parse_job(spec['closed'])
    a.nex = args.nex.resolve()
    data = json.loads((args.keys/'keys.json').read_bytes())
    backend = data['identity']['backend']
    paths = verified(args.weights)
    ids,proof = contexts(a,args.weights/'tokenizer',tmp)
    args.out.mkdir(parents=True,exist_ok=False)
    y,x = np.indices((64,64),dtype='f')*8+4
    d = np.minimum.reduce([((x-cx)/rx)**2+((y-cy)/ry)**2 for cx,cy,rx,ry in spec['eyes']])
    mask = smooth((1.8-d)/1.1)[None,...,None]
    host = MetalHost(paths,ids) if backend=='metal' else TorchHost(paths,ids,backend)
    sampler = Sampler(a,tmp)
    anchor = seq.anchor[None]
    z = anchor+sampler.noise*float(sampler.grid[0])
    prev = np.zeros_like(z)
    for i,t in enumerate(sampler.times):
        eps = host.predict(z/math.hypot(1,sampler.grid[i]),0,float(t))
        z,prev = sampler.step(i,z,eps,prev)
        z = mask*z+(1-mask)*(anchor+sampler.noise*float(sampler.grid[i+1]))
    require(np.isfinite(z).all() and np.array_equal(z[mask[...,0]==0],anchor[mask[...,0]==0]),
            'counterpose escaped orbital mask')
    file = args.out/'closed.f32'
    seal(file,z.astype('<f4').tobytes())
    still = args.out/'closed.png'
    Image.fromarray(rgb8(host.decode(z)[0])).save(still)
    publish(args.out/'pose.json',dict(job=spec,backend=backend,unet=a.steps,tokenization=proof,
            keys_sha256=digest(args.keys/'keys.json'),source_sha256=digest(HERE/'eyepose.py'),
            sha256=digest(file),image_sha256=digest(still),host=host.stats(),
            rss_bytes=rss(),elapsed_s=time.monotonic()-begin))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('keys','weights','nex','spec','out'):
        p.add_argument('--'+k,type=Path,required=True)
    os.environ['NEX_NO_UPDATE']='1'
    with tempfile.TemporaryDirectory(prefix='nex-pose-') as folder:
        generate(p.parse_args(),Path(folder))
