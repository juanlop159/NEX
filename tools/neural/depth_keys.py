"""Checkpointed diffusion of a subject, a separate foreground and moving latent keys."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import sys
import tempfile
import time

import numpy as np

from layers import cubic
from parallax import inverse, plan, validate
from render import HERE, Sampler, WEIGHTS, digest, verified
from worker import MetalHost, TorchHost, contexts, integer, parse_job, require


def read_spec(path):
    require(path.stat().st_size<=8192,'oversized shot')
    def unique(pairs):
        require(len(pairs)==len(dict(pairs)),'duplicate field')
        return dict(pairs)
    spec = json.loads(path.read_bytes(),object_pairs_hook=unique)
    validate(spec)
    return spec


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)


def seal(path,raw):
    # A stale, uncommitted file can only be from the next missing key.
    # Never follow a symlink or replace an input directory.
    require(not path.is_symlink(),'unexpected link')
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)


def publish(path,data):
    seal(path,(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n').encode())


def load_key(folder,record):
    path = folder/record['file']
    require(not path.is_symlink() and path.stat().st_size==65536 and
            digest(path)==record['sha256'],'invalid key checkpoint')
    x = np.fromfile(path,dtype='<f4').reshape(1,64,64,4)
    require(np.isfinite(x).all(),'invalid latent')
    return x


def lineage(spec,nex,backend,proofs,clock):
    names = ['depth_keys.py','parallax.py','lens.nex','layers.py','render.py','sample.nex',
             'worker.py','sd15_mlx.py' if backend=='metal' else 'sd15_torch.py']
    from importlib.metadata import version
    return dict(version='nex-depth-keys/1',job=spec,weights=WEIGHTS,tokenization=proofs,
                backend=backend,os=platform.system(),arch=platform.machine(),
                python=platform.python_version(),numpy=np.__version__,
                runtime=version('mlx' if backend=='metal' else 'torch'),
                cpu_weights=os.environ.get('NEX_CPU_WEIGHTS','eager') if backend=='cpu' else None,
                source_sha256={n:digest(HERE/n) for n in names},nex_sha256=digest(nex),
                track_sha256=hashlib.sha256(json.dumps(clock,sort_keys=True).encode()).hexdigest())


def schedule(spec):
    return [('prop',0,spec['prop']['steps']),('subject',0,spec['subject']['steps'])]+[
        (f'key_{t:03d}',t,spec['subject']['steps']-spec['restart'])
        for t in range(spec['stride'],spec['fps']*spec['seconds']+1,spec['stride'])]


def validate_prefix(folder,doc,identity,complete=False):
    require(doc['identity']==identity,'different job, runtime, source or weights')
    expected = schedule(identity['job'])
    records = doc['records']
    require(len(records)<=len(expected) and (not complete or len(records)==len(expected)),
            'incorrect key count')
    for (name,tick,calls),item in zip(expected,records):
        require((item['file'],item['tick'],item['calls'])==(name+'.f32',tick,calls),'bad key order')
        load_key(folder,item)


def diffusion(host,sampler,context,start,target=None,noise=None):
    x = (noise if noise is not None else sampler.noise)*float(sampler.grid[start])
    if target is not None:
        x = x+target
    previous = np.zeros_like(x)
    for k in range(start,len(sampler.times)):
        eps = host.predict(x/math.hypot(1,sampler.grid[k]),context,float(sampler.times[k]))
        if k==start and start:
            _,previous = sampler.step(k,x,eps,previous)
        x,previous = sampler.step(k,x,eps,previous)
    return x


def run(args,tmp):
    begin = time.monotonic()
    spec = read_spec(args.job)
    clock = plan(args.nex,spec)
    maps = [inverse(r,spec) for r in clock]
    paths = verified(args.weights)
    a,b = [parse_job(spec[key]) for key in ('subject','prop')]
    a.nex = b.nex = args.nex.resolve()
    # Preserve both negative prompts, even when the two subjects differ.
    primary,p1 = contexts(a,args.weights/'tokenizer',tmp)
    foreground,p2 = contexts(b,args.weights/'tokenizer',tmp)
    ids,proofs = primary+foreground,p1+p2
    require(ids[1]!=ids[3],'identical prompt tokens')
    keys = schedule(spec)
    signature = lineage(spec,a.nex,args.backend,proofs,clock)
    state = args.out/'keys.json'
    if args.resume:
        require(not state.is_symlink() and state.stat().st_size<=2**20,'invalid manifest')
        doc = json.loads(state.read_bytes())
        validate_prefix(args.out,doc,signature)
    else:
        args.out.mkdir(parents=True,exist_ok=False)
        doc = dict(identity=signature,records=[],runs=[])
        publish(state,doc)
    done = len(doc['records'])
    stop = len(keys) if args.until is None else args.until
    require(integer(stop,done,len(keys)),'invalid stopping key count')
    if stop==done:
        print('verified',done,'keys, no diffusion')
        return
    sampler = Sampler(a,tmp)
    prop = Sampler(b,tmp)
    host = MetalHost(paths,ids) if args.backend=='metal' else TorchHost(paths,ids,args.backend)
    # The host encoded three pairs sharing ids[0]. The final two
    # conditional rows are the negative and positive tokens of the prop.
    stack = host.mx.stack if args.backend=='metal' else host.torch.stack
    host.ctx = [host.ctx[0],stack([host.ctx[1][1],host.ctx[2][1]])]
    event = dict(reused=done,calls=0)
    doc['runs'].append(event)
    for index in range(done,stop):
        t0 = time.monotonic()
        name,tick,calls = keys[index]
        if index==0:
            x = diffusion(host,prop,1,0)
        elif index==1:
            x = diffusion(host,sampler,0,0)
        else:
            src = load_key(args.out,doc['records'][1])
            flow = maps[tick][0]
            target = cubic(src[0],flow)[None]
            noise = cubic(sampler.noise[0],flow)[None]
            x = diffusion(host,sampler,0,spec['restart'],target,noise)
        require(x.shape==(1,64,64,4) and np.isfinite(x).all(),'nonfinite key')
        file = args.out/(name+'.f32')
        seal(file,x.astype('<f4').tobytes())
        doc['records'].append(dict(tick=tick,file=file.name,sha256=digest(file),calls=calls,
                                   seconds=time.monotonic()-t0))
        event.update(host.stats(),elapsed_s=time.monotonic()-begin,calls=event['calls']+calls,rss_bytes=rss())
        require(signature==lineage(spec,a.nex,args.backend,proofs,clock),'inputs changed during diffusion')
        publish(state,doc)
        print(f'{name} {index+1}/{len(keys)} {calls} calls {time.monotonic()-t0:.2f}s',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('job','weights','nex','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--backend',choices=('metal','cpu','cuda'),required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--until',type=int)
    opts = p.parse_args()
    if not __debug__:
        p.error('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    with tempfile.TemporaryDirectory(prefix='depth-keys-') as folder:
        run(opts,Path(folder))
