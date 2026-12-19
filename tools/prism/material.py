"""Optional 12-step correction of a generated subject. Only locked actor cells enter the set."""
from pathlib import Path
import os
import sys
import tempfile
import subprocess
import time

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'beacon'))
import engine as beacon
from engine import digest,content,require,m,orbit
from render import vector
from mesh import w
from worker import parse_job
from portrait_cast import anchor
from depth_keys import diffusion,load_key
from fit import boxes,solve
from lighting import Player
from parallax import smooth

START=8
COST=20-START


def material(nex,path,rig,engine='run'):
    left,right=rig['eyes']
    args=[(left[0]+right[0])/2,(left[1]+right[1])/2,right[0]-left[0],rig['mouth'][1]]
    require(engine in ('run','interpret'),'engine')
    lines=subprocess.check_output([nex.resolve(),engine,HERE/'material.nex',*map(str,args)],cwd=path,
                                   env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=45).splitlines()
    require(len(lines)==2,'material result')
    prior=vector(lines[0],16384).astype('f').reshape(64,64,4)
    mask=vector(lines[1],4096).astype('f').reshape(64,64,1)
    require(np.isfinite(prior).all() and np.isfinite(mask).all() and
            0<=mask.min()<mask.max()<=1,'invalid prior or support')
    return prior,mask


def task(role,rig):
    desc=role['text'].replace('freckles','subtle freckles')
    return dict(width=512,height=512,regions=[],steps=20,guidance=4.6,
        seed=rig['job']['seed']+2911,
        prompt='editorial photograph of '+desc+', soft light, 85mm portrait, clear eyes, looking at the camera, natural skin tones',
        negative='paint, oversaturated, grain, artificial, makeup, acne, stains, harsh light, jewelry, text, open mouth, blurry')


def parent(cache,role,info):
    directory=cache/role['name']
    require(not directory.is_symlink(),'linked actor')
    for i in range(role['attempts']):
        for label in ('actor','refine'):
            p=directory/str(i)/label
            require(not p.parent.is_symlink() and not p.is_symlink(),'linked stage')
            if (p/'actor.json').is_file() and digest(p/'actor.json')==info['actor']:
                z,source,job,_=anchor(p)
                require(job==info['fit']['rig']['job'] and source==info['actor'] and
                        digest(p/'subject.png')==info['fit']['subject'],'different actor')
                return p,z
    raise ValueError('missing source portrait')


def key(a,role,info):
    return dict(version='nex-prism/1',actor=info['actor'],nex=digest(a.nex),backend=a.backend,
                rig=content(info['fit']),job=task(role,info['fit']['rig']),start=START,
                program=digest(HERE/'material.nex'),host=digest(HERE/'material.py'),weights=w.WEIGHTS)


def create(a,role,stage,info,source,dest):
    stamp=time.monotonic()
    obj=parse_job(source['job'])
    obj.nex=a.nex.resolve()
    prior,_=material(a.nex,stage,info['fit']['rig'])
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        ids,proof=w.contexts(obj,a.weights/'tokenizer',tmp)
        files=w.verified(a.weights)
        host=w.MetalHost(files,ids) if a.backend=='metal' else w.TorchHost(files,ids,a.backend)
        sampler=w.Sampler(obj,tmp)
        z=diffusion(host,sampler,0,START,target=prior[None])
        require(z.shape==(1,64,64,4) and np.isfinite(z).all(),'invalid learned material')
        pixels=w.rgb8(host.decode(z)[0])
    require(key(a,role,info)==source,'material source changed')
    dest.mkdir(exist_ok=False)
    m.seal(dest/'surface.f32',z.astype('<f4').tobytes())
    Image.fromarray(pixels).save(dest/'surface.png')
    m.publish(dest/'surface.json',dict(identity=source,host=host.stats(),proof=proof,
                unet=COST,seconds=time.monotonic()-stamp,rss=m.rss(),png=digest(dest/'surface.png'),
                sha256=digest(dest/'surface.f32')))
