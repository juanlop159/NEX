"""Resume only the affected late diffusion steps of a NEX facial performance."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from depth_keys import diffusion,load_key,publish,rss,seal
from expression import Performance,specification
from layers import cubic
from render import HERE,Sampler,digest,verified
from train_latent import sequence
from worker import MetalHost,TorchHost,contexts,require


def signature(keys,nex,spec):
    return dict(keys=digest(keys/'keys.json'),nex=digest(nex),expression=spec,
                source={n:digest(HERE/n) for n in ('expression.py','expression.nex','expression_keys.py',
                         'train_latent.py','depth_take.py','latent_mix.py','latent_mix.json','fusion.nex')})


def check(out,doc,expected,order,complete):
    require(doc['identity']==expected,'incompatible expression checkpoint')
    rows = doc['frames']
    require(len(rows)<=len(order) and (not complete or len(rows)==len(order)),'incomplete expression')
    for k,row in zip(order,rows):
        require(row['tick']==k and row['file']==f'mouth_{k:03d}.f32','invalid expression order')
        load_key(out,row)


def run(args,tmp):
    start = time.monotonic()
    seq = sequence(args.keys,args.nex)
    spec,job = specification(args.spec,seq.spec)
    keys = json.loads((args.keys/'keys.json').read_bytes())
    backend = keys['identity']['backend']
    perf = Performance(seq,args.nex,spec)
    order = perf.keys
    proof = signature(args.keys,args.nex,spec)
    state = args.out/'expression.json'
    limit = len(order) if args.until is None else args.until
    require(1<=limit<=len(order),'invalid stop count')
    if args.resume:
        require(not args.out.is_symlink() and not state.is_symlink() and state.stat().st_size<2**20,
                'expected a valid manifest')
        doc = json.loads(state.read_bytes())
        check(args.out,doc,proof,order,False)
    else:
        doc = dict(version='nex-expression/1',identity=proof,frames=[],runs=[],
                   min_area=perf.minimum,max_shift_px=perf.peak,backend=backend)
    done = len(doc['frames'])
    require(limit>=done,'checkpoint beyond stop')
    if limit==done:
        print('verified',done,'keys')
        return
    paths = verified(args.weights)
    job.nex = args.nex.resolve()
    ids,tokens = contexts(job,args.weights/'tokenizer',tmp)
    if args.resume:
        require(doc['tokens']==tokens,'prompt tokenization changed')
    else:
        args.out.mkdir(parents=True,exist_ok=False)
        doc['tokens'] = tokens
        publish(state,doc)
    host = MetalHost(paths,ids) if backend=='metal' else TorchHost(paths,ids,backend)
    sampler = Sampler(job,tmp)
    event = dict(reused=done,calls=0)
    doc['runs'].append(event)
    for i,k in enumerate(order[done:limit],start=done):
        t0 = time.monotonic()
        flow = perf.maps[k][0]
        target = cubic(seq.anchor,flow)[None]
        noise = cubic(sampler.noise[0],flow)[None]
        z = diffusion(host,sampler,0,job.steps-spec['steps'],target,noise)
        require(z.shape==(1,64,64,4) and np.isfinite(z).all(),'nonfinite sample')
        file = args.out/f'mouth_{k:03d}.f32'
        seal(file,z.astype('<f4').tobytes())
        doc['frames'].append(dict(tick=k,file=file.name,sha256=digest(file),
                    elapsed_s=time.monotonic()-t0))
        event.update(host.stats(),rss_bytes=rss(),calls=event['calls']+spec['steps'],
                     elapsed_s=time.monotonic()-start)
        require(signature(args.keys,args.nex,spec)==proof,'source or input changed')
        publish(state,doc)
        print(i+1,'/',len(order),'tick',k,'calls',event['calls'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('keys','spec','out','weights','nex'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--until',type=int)
    args = p.parse_args()
    if not __debug__:
        p.error('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    with tempfile.TemporaryDirectory(prefix='nex-expression-') as tmp:
        run(args,Path(tmp))
