"""Two-resolution text-to-image beta. One global latent and four UNet windows."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image, __version__ as pillow

from render import HERE, WEIGHTS, Sampler, digest, vector, verified
from worker import MetalHost, TorchHost, contexts, denoise, integer, parse_job, require


def validate(job,restart):
    a = parse_job(job)
    require(not a.regions and 'protect' not in job,'use a base image without regional passes')
    require(256<=a.width<=640 and 256<=a.height<=640 and
            (a.width+64)*(a.height+64)<=393216,'unsupported window dimensions')
    require(integer(restart,1,a.steps-2) and restart*2>=a.steps and a.steps-restart<=12,
            'use two to twelve late steps')
    return a


def lift(nex,tmp,w,h,seed,sigma):
    raw,weights = subprocess.check_output([str(nex.resolve()),'run',str(HERE/'mosaic.nex'),
                 str(w),str(h),str(seed),str(sigma)],cwd=tmp,timeout=90,
                 env=dict(os.environ,NEX_NO_UPDATE='1')).splitlines()
    return (vector(raw,w*h//4).reshape(1,h//4,w//4,4).astype('<f4'),
            vector(weights,16).astype('f'))


def windows(w,h,ramp):
    """Four overlapping windows. The same partition blends state and history."""
    def partition(pixels):
        side = pixels//8+8
        weights = np.ones(side,'f')
        weights[-16:] = 1-ramp
        return [(0,weights),(side-16,weights[::-1])]
    for y,a in partition(h):
        for x,b in partition(w):
            yield (slice(None),slice(y,y+len(a)),slice(x,x+len(b))), (a[:,None]*b)[None,:,:,None]


def refine(host,sub,x,tiles,start):
    prev = np.zeros_like(x)
    for i in range(start,len(sub.times)):
        then = time.monotonic()
        nxt,clean = np.zeros_like(x),np.zeros_like(x)
        for rect,mask in tiles:
            # All windows read the same old state, including overlap.
            z = x[rect]/math.hypot(1,sub.grid[i])
            eps = host.predict(z,0,float(sub.times[i]))
            history = prev[rect]
            if i==start:
                _,history = sub.step(i,x[rect],eps,history)
            a,b = sub.step(i,x[rect],eps,history)
            nxt[rect] += mask*a
            clean[rect] += mask*b
        x,prev = nxt,clean
        print(f'mosaic {i+1}/{len(sub.times)} {time.monotonic()-then:.2f}s',flush=True)
    return x


def decode(host,x,tiles):
    image = np.zeros((8*x.shape[1],8*x.shape[2],3),'f')
    for (_,y,u),mask in tiles:
        patch = host.decode(x[:,y,u])
        dst = image[8*y.start:8*y.stop,8*u.start:8*u.stop]
        require(patch.shape==(1,*dst.shape),'expected a single NHWC RGB patch')
        dst += patch[0]*mask[0].repeat(8,0).repeat(8,1)
    require(np.isfinite(image).all(),'nonfinite mosaic')
    return np.rint(image.clip(0,1)*255).astype('uint8')


def run(opts,job,tmp):
    begin = time.monotonic()
    a = validate(job,opts.restart)
    a.nex = opts.nex.resolve()
    binary = digest(a.nex)
    metal = opts.backend=='metal'
    sources = ['mosaic.nex','mosaic.py','sample.nex','render.py','worker.py',
               'sd15_mlx.py' if metal else 'sd15_torch.py']
    before = {f:digest(HERE/f) for f in sources}
    sampler = Sampler(a,tmp)
    sub = Sampler(SimpleNamespace(**{**vars(a),'width':a.width+64,'height':a.height+64}),tmp)
    sigma = float(sub.grid[opts.restart])
    require(sigma<=1.2,'restart noise too high')
    ids,proofs = contexts(a,opts.weights/'tokenizer',tmp)
    paths = verified(opts.weights)
    host = MetalHost(paths,ids) if metal else TorchHost(paths,ids,opts.backend)
    opts.out.mkdir(parents=True,exist_ok=False)
    z,rgb,_ = denoise(host,sampler,0,0,sampler.noise*float(sampler.grid[0]))
    rgb.tofile(tmp/'decoded.rgb')
    sampler.run(2)
    (opts.out/'base.png').write_bytes((tmp/'image.png').read_bytes())
    z.astype('<f4').tofile(tmp/'base.f32')
    base_time = time.monotonic()-begin
    seed = a.seed%2147483646+1
    x,ramp = lift(a.nex,tmp,a.width,a.height,seed,sigma)
    tiles = list(windows(a.width,a.height,ramp))
    output = refine(host,sub,x,tiles,opts.restart)
    pixels = decode(host,output,tiles)
    Image.fromarray(pixels).save(opts.out/'image.png')
    require(before=={f:digest(HERE/f) for f in sources} and binary==digest(a.nex),'render inputs changed')
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    elapsed = time.monotonic()-begin
    report = dict(version='nex-mosaic/1',backend=opts.backend,**host.stats(),
                  os=platform.system(),arch=platform.machine(),python=platform.python_version(),
                  numpy=np.__version__,pillow=pillow,source_sha256=before,nex_sha256=binary,
                  weights=WEIGHTS,job=job,tokenization=proofs,restart=opts.restart,sigma=sigma,
                  initial_latent_sha256=digest(tmp/'base.f32'),restart_seed=seed,
                  refined_latent_sha256=hashlib.sha256(output.astype('<f4').tobytes()).hexdigest(),
                  outputs={f:digest(opts.out/f) for f in ('base.png','image.png')},
                  unet_calls=a.steps+4*(a.steps-opts.restart),width=a.width*2,height=a.height*2,
                  process_rss_bytes=rss if sys.platform=='darwin' else rss*1024,
                  base_s=base_time,refine_s=elapsed-base_time,elapsed_s=elapsed)
    (opts.out/'receipt.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('nex','weights','job','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--backend',choices=['cpu','metal','cuda'],required=True)
    p.add_argument('--restart',type=int,required=True)
    opts = p.parse_args()
    if not __debug__ or opts.out.exists() or opts.job.stat().st_size>8192:
        p.error('enable assertions, use a small job and a fresh output directory')
    os.environ['NEX_NO_UPDATE'] = '1'
    with tempfile.TemporaryDirectory(prefix='nex-mosaic-') as tmp:
        run(opts,json.loads(opts.job.read_bytes()),Path(tmp))
