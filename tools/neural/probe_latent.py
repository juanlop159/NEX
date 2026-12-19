"""Withhold Sienna steps from the predictor and score against separate U-Net calls."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from depth_keys import diffusion,publish,read_spec,rss,seal
from depth_take import rgb8
from latent_mix import candidates,mixture,predict
from layers import cubic
from render import HERE,Sampler,digest,verified
from train_latent import sequence
from worker import MetalHost,TorchHost,contexts,parse_job,require


def run(args,tmp):
    begin = time.monotonic()
    seq = sequence(args.keys,args.nex)
    spec = seq.spec
    require(spec==read_spec(HERE/'shots/sienna.json'),'holdout split must be Sienna')
    import json
    backend = json.loads((args.keys/'keys.json').read_bytes())['identity']['backend']
    paths = verified(args.weights)
    job = parse_job(spec['subject'])
    job.nex = args.nex.resolve()
    ids,_ = contexts(job,args.weights/'tokenizer',tmp)
    sampler = Sampler(job,tmp)
    args.out.mkdir(exist_ok=False,parents=True)
    host = MetalHost(paths,ids) if backend=='metal' else TorchHost(paths,ids,backend)
    log = []
    # One withheld sample per gap. Rotate 1/4, 1/2 and 3/4 independently
    # of image content. The predictor cannot see the new diffusion result.
    for i,left in enumerate(range(0,len(seq.clock)-1,4)):
        k = left+1+i%3
        require(k not in seq.keys,'probe overlaps a key')
        field = seq.maps[k][0]
        base = cubic(seq.anchor,field)
        features,opts = candidates(seq,k,left,left+4)
        learned = base+mixture(predict(args.nex,features),opts)
        pred = {'learned':learned,'aligned':base+opts[:,:,0],'direct':base+opts[:,:,1],
                'sharp':base+opts[:,:,2]}
        noise = cubic(sampler.noise[0],field)[None]
        truth = diffusion(host,sampler,0,spec['restart'],base[None],noise)[0]
        file = args.out/f'probe_{k:03d}.f32'
        seal(file,truth.astype('<f4').tobytes())
        def decode(z):
            return rgb8(host.decode(z[None])[0])[32:-32,32:-32].astype('f')
        target = decode(truth)
        def error(z):
            return dict(mse=float(np.mean((truth-z)**2)),mae=float(np.mean(abs(decode(z)-target))))
        record = dict(tick=k,truth_sha256=digest(file),latent=hashlib.sha256(learned.astype('<f4').tobytes()).hexdigest(),
                      scores={method:error(z) for method,z in pred.items()})
        log.append(record)
        print(k,record['scores']['learned'],flush=True)
    summary = {method:{key:float(np.mean([r['scores'][method][key] for r in log]))
                       for key in ('mse','mae')} for method in pred}
    publish(args.out/'score.json',dict(frames=log,summary=summary,backend=backend,elapsed_s=time.monotonic()-begin,
            rss_bytes=rss(),unet_calls=len(log)*(job.steps-spec['restart']),host=host.stats(),
            model_sha256=digest(HERE/'latent_mix.json'),keys_sha256=digest(args.keys/'keys.json')))
    print(summary)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('weights','keys','nex','out'):
        p.add_argument('--'+key,type=Path,required=True)
    os.environ['NEX_NO_UPDATE']='1'
    with tempfile.TemporaryDirectory(prefix='nex-probe-') as folder:
        run(p.parse_args(),Path(folder))
