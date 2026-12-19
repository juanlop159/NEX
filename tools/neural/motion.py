"""Short experimental SD1.5 sequences. No input images or external services."""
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
import wave

import numpy as np

from render import HERE, WEIGHTS, Sampler, digest, vector, verified
from worker import MetalHost, TorchHost, contexts, integer, parse_job, require


def parse_motion(job):
    fields = {'prompt','end','negative','width','height','frames','fps','steps',
              'seed','guidance','share'}
    require(type(job) is dict and set(job)-{'memory','joint','head','surface','digit','acuity','hand','pin','layers'}==fields, 'invalid sequence fields')
    require(job.get('memory','spatial') in ('spatial','moments'),'invalid memory')
    base = {k:v for k,v in job.items() if k not in ('frames','fps','end','share','memory','joint','head','surface','digit','acuity','hand','pin','layers')}
    a = parse_job(dict(base,regions=[]))
    parse_job(dict(base,prompt=job['end'],regions=[]))
    require(a.prompt.strip()!=job['end'].strip(), 'different prompts required')
    require(integer(job['frames'],2,16) and integer(job['steps'],4,30), 'sequence budget')
    require(integer(job['fps'],1,24) and 48000%job['fps']==0, 'invalid frame rate')
    require(type(job['share']) in (float,int) and 0<=job['share']<=.85,'invalid sharing')
    require(job['frames']*a.steps*a.width*a.height<=64000000,'pixel-step budget')
    if 'layers' in job:
        from layers import rows
        rows(job)
    if 'joint' in job:
        from articulation import validate
        validate(job)
    if 'head' in job:
        from head_turn import validate
        validate(job)
    if 'surface' in job:
        from surface import validate
        validate(job)
    if 'acuity' in job:
        require('surface' in job and type(job['acuity']) in (int,float)
                and 0<job['acuity']<=1, 'acuity requires a surface and strength in (0,1]')
    if 'digit' in job:
        from digit import validate
        validate(job)
    if 'hand' in job:
        from chord import validate
        validate(job)
    if 'pin' in job:
        from pin import validate
        validate(job)
    return a


def plan(nex, job, tmp):
    parse_motion(job)
    args = [job[k] for k in ('frames','steps','share')]
    track,sharing = subprocess.check_output([str(nex.resolve()),'run',str(HERE/'temporal.nex'),
        *map(str,args)],cwd=tmp,timeout=60,env=dict(os.environ,NEX_NO_UPDATE='1')).splitlines()
    return vector(track,args[0]).tolist(),vector(sharing,args[1]).tolist()


class Memory:
    """Single-step stream. The two CFG rows and all layers stay separate."""
    def __init__(self,mode='spatial'):
        self.mode = mode
        self.anchor = {}
        self.previous = {}
        self.frame = -1

    def start(self,frame,weight):
        if frame==0:
            self.anchor.clear()
            self.previous.clear()
        elif frame!=self.frame+1 or weight!=self.weight:
            raise ValueError('out of order or stale trajectory')
        self.frame,self.weight = frame,weight
        self.seen = set()

    @staticmethod
    def moments(x):
        if type(x).__module__.startswith('mlx'):
            import mlx.core as mx
            x = x.astype(mx.float32)
        if hasattr(x,'dim'):  # torch
            mean = x.mean(dim=1,keepdim=True)
            variance = x.var(dim=1,keepdim=True,unbiased=False)
        else:  # MLX or NumPy
            mean = x.mean(axis=1,keepdims=True)
            variance = ((x-mean)**2).mean(axis=1,keepdims=True)
        return mean,(variance+1e-5)**.5

    def apply(self,key,value):
        if not self.weight or not key.startswith('up_blocks.') or not key.endswith(
                ('.attn1.to_k','.attn1.to_v')):
            return value
        require(key not in self.seen,'duplicate attention layer')
        self.seen.add(key)
        state = self.moments(value) if self.mode=='moments' else value
        if self.frame==0:
            self.anchor[key]=state
            self.previous[key]=state
            return value
        require(key in self.anchor,'missing anchor')
        # Keep the previous raw projection or its statistics, before mixing.
        anchor,prior = self.anchor[key],self.previous[key]
        self.previous[key]=state
        if self.mode=='moments':
            mean,sd = (.65*a+.35*b for a,b in zip(anchor,prior))
            context = (value-state[0])*(sd/state[1])+mean
            if type(value).__module__.startswith('mlx'):
                context = context.astype(value.dtype)
        else:
            context = .65*anchor+.35*prior
        return (1-self.weight)*value+self.weight*context

    def adapt(self,parent):
        memory = self
        class TemporalModel(parent):
            def linear(self,x,key):
                return memory.apply(key,super().linear(x,key))
        return TemporalModel


def encode_movie(nex,destination,fps,count):
    with wave.open(str(destination/'resonance.wav'),'wb') as stream:
        stream.setparams((2,2,48000,0,'NONE','not compressed'))
        stream.writeframes(bytes(count*(48000//fps)*4))
    subprocess.run([str(nex.resolve()),'movie','.',str(fps),str(count),'motion.avi'],
                   cwd=destination,env=dict(os.environ,NEX_NO_UPDATE='1'),check=True,timeout=120)


def validate_batch(jobs):
    require(type(jobs) is list and 2<=len(jobs)<=4,'expected 2 to 4 variants')
    keys = set()
    for job in jobs:
        parse_motion(job)
        require('pin' in job,'only pinned surface variants share diffusion')
        # Strict equality even on numeric spellings. Only local decoder
        # strengths and the pin controls may differ after denoising.
        core = {k:v for k,v in job.items() if k not in ('acuity','pin')}
        core['head'] = {k:v for k,v in job['head'].items() if k!='features'}
        keys.add(json.dumps(core,sort_keys=True,allow_nan=False))
    require(len(keys)==1 and all(j not in jobs[:i] for i,j in enumerate(jobs)),
            'distinct decoder settings on identical diffusion inputs required')


def run(opts,job,tmp,*,variants=None):
    start = time.monotonic()
    if variants is not None:
        validate_batch(variants)
        require(job is variants[0],'use the first job as the diffusion source')
    a = parse_motion(job)
    a.nex = opts.nex.resolve()
    binary = digest(a.nex)
    metal = opts.backend=='metal'
    sources = ['temporal.nex','motion.py','sample.nex','render.py','worker.py',
               'sd15_mlx.py' if metal else 'sd15_torch.py']
    if 'layers' in job:
        sources.extend(['layers.nex','layers.py','articulation.py'])
    if 'joint' in job:
        sources.extend(['joint.nex','articulation.py'])
    if 'head' in job:
        sources.extend(['head.nex','head_turn.py','articulation.py'])
    if 'surface' in job:
        sources.extend(['surface.py','surface.nex'])
    if 'acuity' in job:
        sources.append('acuity.py')
    if 'digit' in job:
        sources.extend(['digit.nex','digit.py'])
    if 'hand' in job:
        sources.extend(['digit.nex','digit.py','chord.py'])
    if 'pin' in job:
        sources.append('pin.py')
    fingerprints = {f:digest(HERE/f) for f in sources}
    opts.out.mkdir(parents=True,exist_ok=False)
    track,sharing = plan(a.nex,job,tmp)
    a.regions = [dict(prompt=job['end'])]
    ids,proofs = contexts(a,opts.weights/'tokenizer',tmp)
    require(ids[1]!=ids[2], 'identical tokenized endpoints')
    sampler = Sampler(a,tmp)
    paths = verified(opts.weights)
    memory = Memory(job.get('memory','spatial'))
    decoder = None
    control = job.get('layers',job.get('joint'))
    if control:
        from articulation import FeatureGuide
        features = FeatureGuide(control.get('features',0),metal)
        features.anchor_count = 1
        if features.weight:
            decoder = features.adapt
    if 'head' in job:
        from head_turn import HeadGuide, SingleGuide
        guide = SingleGuide if job['head'].get('single') else HeadGuide
        if 'surface' in job:
            from surface import SurfaceGuide
            guide = SurfaceGuide
        if 'acuity' in job:
            from acuity import AcuityGuide
            guide = AcuityGuide
        if 'pin' in job:
            from pin import PinnedGuide
            guide = PinnedGuide
        features = guide(job['head']['features'],metal)
        if 'acuity' in job:
            features.strength = job['acuity']
        if 'pin' in job:
            features.configure(job,track)
        if features.weight:
            decoder = features.adapt
    host = (MetalHost(paths,ids,memory.adapt,decoder) if metal else
            TorchHost(paths,ids,opts.backend,memory.adapt,decoder))
    first,last = host.ctx
    host.ctx = [first if t==0 else last if t==1 else
                (1-t)*first+t*last for t in track]
    extra = {}
    if opts.backend=='cpu':
        extra['cpu_weights'] = os.getenv('NEX_CPU_WEIGHTS','eager')
    order = range(len(track))
    if 'head' in job:
        from head_turn import render
        memory.start(0,0)
        if 'surface' in job:
            from surface import sequence
            states,timings,maps = sequence(sampler,a,host,tmp,track,job,features)
        else:
            states,timings,maps = render(sampler,a,host,tmp,track,job['head'],features)
        extra['projection'] = maps
        if not job['head'].get('single'):
            order = [0,len(track)-1,*range(1,len(track)-1)]
    elif control:
        from articulation import render, project
        if 'layers' in job:
            from layers import Layers
            project = Layers(a,tmp,job,track)
            extra['layer_track'] = project.proofs
        memory.start(0,0)
        if 'digit' in job:
            from digit import Finger
            project = Finger(a,tmp,job)
            extra['digit_track'] = project.proofs
        if 'hand' in job:
            from chord import Hand
            project = Hand(a,tmp,job,track)
            extra['hand_track'] = project.proofs
        states,timings = render(sampler,a,host,tmp,track,control,features,project)
    else:
        states = [(sampler.noise*float(sampler.grid[0]),np.zeros_like(sampler.noise)) for _ in track]
        timings = []
        for step,timestep in enumerate(sampler.times):
            begin = time.monotonic()
            for i,(x,prev) in enumerate(states):
                memory.start(i,sharing[step])
                z = x/math.hypot(1,sampler.grid[step])
                prediction = host.predict(z,i,float(timestep))
                if sharing[step]:
                    require(len(memory.seen)==18,'incomplete temporal attention')
                states[i]=sampler.step(step,x,prediction,prev)
            timings.append(time.monotonic()-begin)
            print(f"{step+1}/{a.steps}: {timings[-1]:.3f}s",flush=True)
    diffusion_seconds = time.monotonic()-start
    for take,job in enumerate(variants or [job],1):
        begin = start
        outdir = opts.out
        if variants:
            outdir = opts.out/str(take)/'render'
            outdir.mkdir(parents=True,exist_ok=False)
            if take>1:
                begin = time.monotonic()
                features.configure(job,track)
            extra['batch'] = dict(take=take,count=len(variants),source=1,
                                  shared_seconds=diffusion_seconds,
                                  unet_calls=(job['steps']+(job['frames']-1)*
                                             (job['steps']-job['head']['restart'])) if take==1 else 0)
            if take>1:
                timings = []  # All sampler times are attached to take 1 only.
        frames = []
        for i in order:
            x,_ = states[i]
            rgb = host.decode(x)
            require(np.isfinite(rgb).all(), 'nonfinite decoder')
            np.rint(np.clip(rgb,0,1)*255).astype('uint8').tofile(tmp/'decoded.rgb')
            sampler.run(2)
            path = outdir/f'frame_{i:03d}.png'
            path.write_bytes((tmp/'image.png').read_bytes())
            frames.append(dict(file=path.name,sha256=digest(path),
                               latent=hashlib.sha256(x.tobytes()).hexdigest()))
        frames.sort(key=lambda r:r['file'])
        if decoder:
            require(features.index==len(frames)-features.anchor_count,'missing decoder guidance')
        encode_movie(opts.nex,outdir,job['fps'],len(frames))
        require(fingerprints=={f:digest(HERE/f) for f in sources} and binary==digest(a.nex),
                'sources or NEX executable changed during generation')
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        receipt = dict(version='nex-motion/1',backend=opts.backend,**host.stats(),
                       os=platform.system(),arch=platform.machine(),python=platform.python_version(),
                       numpy=np.__version__,nex_sha256=binary,weights=WEIGHTS,job=job,
                       source_sha256=fingerprints,tokenization=proofs,
                       noise_sha256=hashlib.sha256(sampler.noise.tobytes()).hexdigest(),
                       frames=frames,track=track,sharing=sharing,
                       **extra,
                       **({'frame_seconds':timings} if control or 'head' in job else {'step_seconds':timings}),
                       movie_sha256=digest(outdir/'motion.avi'),audio='silent PCM',
                       process_rss_bytes=rss if sys.platform=='darwin' else rss*1024,
                       elapsed_s=time.monotonic()-begin)
        (outdir/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('job','nex','weights','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--batch',action='store_true')
    p.add_argument('--backend',choices=['metal','cpu','cuda'],required=True)
    opts = p.parse_args()
    if not __debug__ or opts.out.exists() or opts.job.stat().st_size>(32768 if opts.batch else 8192):
        p.error('enable assertions, provide a small job and a fresh output directory')
    os.environ['NEX_NO_UPDATE']='1'
    with tempfile.TemporaryDirectory(prefix='nex-motion-') as temp:
        spec = json.loads(opts.job.read_bytes())
        if opts.batch:
            validate_batch(spec)
            run(opts,spec[0],Path(temp),variants=spec)
        else:
            run(opts,spec,Path(temp))


if __name__=='__main__':
    main()
