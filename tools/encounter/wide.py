"""Diffuse full 768x512 sets, with the actor registered on the latent grid."""
import argparse
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
CAST = HERE.parent/'casting'
sys.path[:0] = [str(CAST),str(CAST/'agent')]
from shot import DEFAULT
from stages import cast, stage
from production import lids, silhouette
from edges.trim import outline
from take import sources as cast_sources
from fit import NEURAL
from direction import content
from depth_keys import load_key, publish, rss, seal
from depth_take import rgb8
from portrait_cast import anchor, manifest
from recast import matte, constrain, fingerprint
from render import WEIGHTS, Sampler, digest, verified
from worker import require, parse_job, contexts, MetalHost, TorchHost


def versions():
    files = [Path(__file__), CAST/'agent/shot.py', CAST/'edges/trim.py']
    return dict(parent=content(cast_sources()), **{p.name:digest(p) for p in files})


def align(rig, side):
    center = (rig['eyes'][0][0]+rig['eyes'][1][0])/2
    return int(np.clip(round((384-side*109-center)/8),0,32))


def pad(x, start):
    require(x.shape[:2]==(64,64) and 0<=start<=32, 'latent insert')
    return np.pad(x,((0,0),(start,32-start),(0,0)))


def setup(a):
    if not a.spec['role']:
        return dict(job=a.spec['job']), np.zeros((64,96,4),'f'), np.zeros((64,96,1),'f'), None
    role = a.spec['role']
    a.text, a.seed, a.attempts = role['text'],role['seed'],role['attempts']
    folder, fitted = cast(a)
    rig = fitted['rig']
    pose = lids(rig,a.text,role['blink'])
    polygon = silhouette(rig)
    if role['trim']:
        polygon = outline(folder/'subject.png',rig,polygon,True)
        for orbit, eye in zip(pose['eyes'],rig['eyes']):
            orbit[2:] = [max(16,1.04*eye[2]),max(12,.74*eye[2])]
    pose_dir = a.assets/('lids-'+content(pose)[:16])
    stage(a,pose_dir,NEURAL/'portrait_cast.py',pose,folder)
    subject,parent,job,backend = anchor(folder)
    require(job==rig['job'] and backend==a.backend, 'different portrait')
    closed = load_key(pose_dir,dict(file='closed.f32',sha256=manifest(pose_dir/'pose.json')['sha256']))[0]
    change = closed!=subject
    support = dict(job=job,outline=polygon,band=16 if role['trim'] else 32,shift=[0,0])
    local = matte(a.nex,support)
    for x,y,r,*_ in rig['eyes']+[rig['mouth']]:
        require(all(local[int(y//8),int(u//8),0]==1 for u in (x-r,x,x+r)), 'landmark outside hold')
    require(not change[local[...,0]<1].any(),'lid outside hold')
    start = align(rig,role['side'])
    info = dict(job=a.spec['job'],offset=start,actor=parent,fit=fitted,support=support,
                pose=digest(pose_dir/'pose.json'),lids=pose)
    return info,pad(subject,start),pad(local,start),pad(closed,start)


def run(a,tmp):
    start = time.monotonic()
    require(__debug__ and not a.out.exists() and not a.out.is_symlink(),'use a fresh directory')
    require(set(a.spec)=={'job','role'},'shot keys')
    job = parse_job(a.spec['job'])
    require((job.width,job.height)==(768,512) and not job.regions and job.steps<=24, 'wide job')
    job.nex = a.nex.resolve()
    src,binary = versions(),digest(job.nex)
    a.log = []
    info,reference,mask,_ = setup(a)
    paths = verified(a.weights)
    ids,proof = contexts(job,a.weights/'tokenizer',tmp)
    host = MetalHost(paths,ids) if a.backend=='metal' else TorchHost(paths,ids,a.backend)
    sampler = Sampler(job,tmp)
    x = sampler.noise*float(sampler.grid[0])+reference*mask
    prev = np.zeros_like(x)
    for i,t in enumerate(sampler.times):
        pred = host.predict(x/math.hypot(1,sampler.grid[i]),0,float(t))
        x,prev = sampler.step(i,x,pred,prev)
        x = constrain(x,reference,sampler.noise,sampler.grid[i+1],mask)
    locked = mask[...,0]==1
    require(x.shape==(1,64,96,4) and np.isfinite(x).all() and
            np.array_equal(x[0][locked],reference[locked]),'wide interior changed')
    a.out.mkdir(parents=True)
    seal(a.out/'plate.f32',x.astype('<f4').tobytes())
    Image.fromarray(rgb8(host.decode(x)[0])).save(a.out/'plate.png')
    require(src==versions() and binary==digest(job.nex),'source changed')
    receipt = dict(version='nex-wide/1',spec=a.spec,info=info,stages=a.log,backend=a.backend,
        weights=WEIGHTS,source=src,nex=binary,tokenization=proof,mask=fingerprint(mask),locked=int(locked.sum()),
        sha256=digest(a.out/'plate.f32'),png=digest(a.out/'plate.png'),host=host.stats(),
        unet=job.steps+sum(s['unet'] for s in a.log if not s['cached']),seconds=time.monotonic()-start,rss_bytes=rss())
    publish(a.out/'plate.json',receipt)
    print(receipt['png'],round(receipt['seconds'],2),receipt['locked'],receipt['host'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('nex','spec','assets','weights','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--backend',choices=['cpu','metal','cuda'],required=True)
    a = p.parse_args()
    os.environ['NEX_NO_UPDATE']='1'
    a.spec = manifest(a.spec)
    a.replay = False
    with tempfile.TemporaryDirectory() as d:
        run(a,Path(d))
