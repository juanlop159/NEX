"""Build a small reusable bank of text-conditioned states. No output frame is an input."""
import json
import os
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

from depth_keys import seal
from dupla import (HERE, WEIGHTS, MetalHost, TorchHost, digest, exposure, fingerprint,
                   contexts, Sampler, parse_job, publish, rgb8, require, rss, verified)
from head_turn import project, displacement, resample
from orilla_neck import extend
from orilla_moon import illuminate
from orilla_scene import background, controls
from orilla_state import advance, locate, prepare, replay, signature
from production import lids

ANGLES = (-12,-6,0,6,12)
SIZE = (6,64,64,4)
LEGACY = 'nex-vigia-bank/1'
VERSION = 'nex-vigia-bank/2'
# The exact pre-camera writer shipped in Vigía and Faceta. All other
# files in the v1 contract must still match the active runtime byte for byte.
V1_WRITER = '5b4aa2f2a79523b957c3e1d38f64adfccd9109931aef59e036fc99efacc59c8f'


def provenance(backend, version=VERSION):
    files = ('vigia_bank.py','orilla_state.py','orilla_scene.py','orilla_moon.py','orilla_moon.nex',
             'orilla.nex','orilla_neck.py','head_turn.py','head.nex','articulation.py','dupla.py',
             'dupla_light.nex','depth_keys.py','worker.py','sample.nex','render.py',
             '../casting/production.py','../casting/fit.nex','../casting/fit.py','../casting/contour.py',
             'sd15_mlx.py' if backend=='metal' else 'sd15_torch.py')
    sources = {f:digest(HERE/f) for f in files}
    if version==LEGACY:
        sources['vigia_bank.py']=V1_WRITER
    else:
        require(version==VERSION,'unknown bank version')
        for f in ('penumbra_camera.nex','penumbra_zoom.nex','penumbra_zoom.py'):
            sources[f]=digest(HERE/f)
    return sources


def mode(backend):
    return os.getenv('NEX_CPU_WEIGHTS','eager') if backend=='cpu' else backend


def closed(host, sampler, base, eyes):
    # Same stencil and 18-step masked denoising used by Prism. Different
    # negative conditioning from the open portrait, in a separate context.
    y,x = np.indices((64,64),dtype='f')*8+4
    radius = np.minimum.reduce([((x-u)/rx)**2+((y-v)/ry)**2 for u,v,rx,ry in eyes])
    w = np.clip((1.8-radius)/1.1,0,1)[None,...,None]
    w = w*w*(3-2*w)
    z = base + sampler.noise*float(sampler.grid[0])
    prev = np.zeros_like(z)
    steps = []
    for i in range(18):
        z,prev = advance(host,sampler,0,i,z,prev)
        neutral = base + sampler.noise*float(sampler.grid[i+1])
        z = neutral + w*(z-neutral)
        steps.append(fingerprint(z))
    return z, steps


def build(a, specs, tmp):
    start = time.monotonic()
    output = a.out
    ids, proofs, samplers = [], [], []
    for spec in specs:
        task = parse_job(spec)
        task.nex = a.nex
        ctx, proof = contexts(task,a.weights/'tokenizer',tmp)
        if not ids:
            ids.append(ctx[0])
        require(ids[0]==ctx[0],'inconsistent negative conditioning')
        ids.append(ctx[1])
        proofs.extend(proof)
        if len(samplers)<2:
            samplers.append(Sampler(task,tmp))
    main, scene = samplers
    sig = signature(a.backend,specs[0],main,proofs[0],a.nex)
    states = replay(a.reuse,sig) if a.reuse else None
    paths = verified(a.weights)
    output.mkdir(exist_ok=False)
    def model(context):
        return MetalHost(paths,context) if a.backend=='metal' else TorchHost(paths,context,a.backend)
    host = model(ids)
    if states is None:
        states = prepare(host,main,sig,output)
    camera=dict(close=a.close,original=fingerprint(states),zoom=None)
    if a.close:
        from penumbra_zoom import register
        states,component,eye,camera['zoom']=register(host,states,specs[0],a.nex,output,tmp)
    else:
        component,eye,_ = locate(host,states,specs[0],a.nex,output)
    fields = controls(a.nex,tmp,component,eye)
    solver=background
    if camera['zoom']:
        from penumbra_zoom import expose
        solver=expose
    x, record, cache = solver(host,samplers,states,fields,exposure(main,a.side))
    offset, record['moon'] = illuminate(a,tmp,eye,host,x,fields[0])
    front = x+offset
    Image.fromarray(rgb8(host.decode(front)[0])).save(output/'scene.png')
    body = np.concatenate([v[0] for v in cache],axis=-1)
    cfg = SimpleNamespace(nex=a.nex,width=512,height=512)
    poses, latent = [], []
    head = dict(start=[*eye,0],finish=[*eye,0])
    origin,_ = project(cfg,tmp,head,0.)
    for angle in ANGLES:
        head['finish'][-1] = angle
        mesh, receipt = project(cfg,tmp,head,1.)
        trace = []
        if angle:
            flow = extend(displacement(origin,mesh,head),mesh,eye,angle)
            z,p = np.split(resample(body,flow,8)[0][None],2,axis=-1)
            for i in range(16,20):
                z,p = advance(host,scene,1,i,z,p)
                trace.append(fingerprint(z))
            pose = z+offset
        else:
            pose = front
        latent.append(pose[0])
        poses.append(dict(degrees=angle,projection=receipt,states=trace,sha256=fingerprint(pose)))
    setup = host.stats()
    del host
    fit = json.loads((output/'fit.json').read_bytes())
    spec = lids(fit['rig'],'',3)
    blink = parse_job(spec['closed'])
    blink.nex = a.nex
    ctx, proof = contexts(blink,a.weights/'tokenizer',tmp)
    host = model(ctx)
    target, steps = closed(host,Sampler(blink,tmp),front,spec['eyes'])
    latent.append(target[0])
    Image.fromarray(rgb8(host.decode(target)[0])).save(output/'rest.png')
    bank = np.asarray(latent,dtype='<f4')
    require(bank.shape==SIZE and np.isfinite(bank).all(),'bad latent bank')
    calls = (0 if a.reuse else len(states))+len(record['trace'])+sum(len(p['states']) for p in poses)+len(steps)
    require(calls==a.budget,'wrong inference budget')
    seal(output/'poses.f32',bank.tobytes())
    data = dict(version=VERSION,backend=a.backend,mode=mode(a.backend),nex=digest(a.nex),
                weights=WEIGHTS,sources=provenance(a.backend),specs=specs,side=a.side,
                actor=sig,tokenizer=proofs,prefix=fingerprint(states),reused=bool(a.reuse),
                eye=eye,scene=record,poses=poses,lids=dict(spec=spec,proof=proof,steps=steps,
                sha256=fingerprint(target)),unet=calls,host=setup,lid_host=host.stats(),
                files={name:digest(output/name) for name in
                       ('fit.json','component.png','scene.png','rest.png','estimate.png','poses.f32')},
                seconds=time.monotonic()-start,rss_bytes=rss())
    data['camera']=camera
    if camera['zoom']:
        data['files']['wide.png']=digest(output/'wide.png')
    publish(output/'bank.json',data)
    return data
