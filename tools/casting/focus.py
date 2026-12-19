"""Recompose a small generated portrait and refine it from the late noise schedule."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from PIL import Image

from fit import HERE, boxes
from depth_keys import diffusion, publish, rss, seal
from depth_take import rgb8
from portrait_cast import anchor
from render import digest, verified, WEIGHTS, Sampler, vector
from worker import contexts, MetalHost, TorchHost, parse_job, require


def sample(nex, folder, face):
    lines = subprocess.check_output([str(nex.resolve()),'run',str(HERE/'focus.nex'),
                                      *map(str,face[:3])],cwd=folder,timeout=30,
                                      env=dict(os.environ,NEX_NO_UPDATE='1')).splitlines()
    region = vector(lines[0],3)
    z = vector(lines[1],16384).astype('f').reshape(1,64,64,4)
    require(np.isfinite(z).all(),'invalid camera field')
    return region.tolist(),z


def run(a,tmp):
    start=time.monotonic()
    _,parent,job,_=anchor(a.actor)
    obs=boxes(a.actor/'subject.png')
    region,z=sample(a.nex,a.actor,obs['face'])
    task=parse_job(job)
    require(task.steps==20,'unexpected sampler')
    task.nex=a.nex.resolve()
    paths=verified(a.weights)
    ids,proof=contexts(task,a.weights/'tokenizer',tmp)
    sampler=Sampler(task,tmp)
    host=MetalHost(paths,ids) if a.backend=='metal' else TorchHost(paths,ids,a.backend)
    refined=diffusion(host,sampler,0,a.start,target=z)
    require(refined.shape==z.shape and np.isfinite(refined).all(),'nonfinite focus')
    a.out.mkdir(parents=True,exist_ok=False)
    file=a.out/'subject.f32'
    png=a.out/'subject.png'
    seal(file,refined.astype('<f4').tobytes())
    Image.fromarray(rgb8(host.decode(refined)[0])).save(png)
    require(anchor(a.actor)[1]==parent,'source changed')
    receipt=dict(version='nex-actor/1',backend=a.backend,job=job,keys_sha256=None,
        nex_sha256=digest(a.nex),source_sha256=digest(HERE/'focus.py'),weights=WEIGHTS,
        tokenization=proof,sha256=digest(file),image_sha256=digest(png),unet=20-a.start,
        seconds=time.monotonic()-start,rss_bytes=rss(),host=host.stats(),
        focus=dict(parent=parent,boxes=obs,crop=region,start=a.start,program=digest(HERE/'focus.nex')))
    publish(a.out/'actor.json',receipt)
    print('refined',region,receipt['seconds'],receipt['sha256'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('nex','actor','weights','out'):
        p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--backend',choices=('cpu','metal','cuda'),required=True)
    p.add_argument('--start',type=int,choices=(7,8,11),default=7)
    a=p.parse_args()
    require(__debug__,'assertions needed')
    with tempfile.TemporaryDirectory() as tmp:
        run(a,Path(tmp))
