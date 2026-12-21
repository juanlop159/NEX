"""Couple an unfinished portrait with a separate environment trajectory."""
import subprocess
import time

import cv2
import numpy as np
from PIL import Image

from dupla import (HERE, MetalHost, Sampler, TorchHost, WEIGHTS, contexts, digest,
                   exposure, fingerprint, parse_job, publish, require, rgb8, rss, vector, verified)
from orilla_state import advance, locate, prepare, replay, signature


def controls(nex, tmp, component, eye):
    grid = component.reshape(64, 8, 64, 8).sum((1, 3)).astype('uint8')
    (tmp/'cover.u8').write_bytes(grid.tobytes())
    rows = subprocess.check_output([nex, 'run', HERE/'orilla.nex', *map(str, eye)],
                                   cwd=tmp, timeout=60).splitlines()
    require(len(rows) == 4, 'field count')
    mask, noise, lamp = [vector(row, 4096).reshape(1, 64, 64, 1).astype('<f4') for row in rows[:3]]
    return mask, noise, lamp, vector(rows[-1], 40).reshape(20, 2)


def background(host, samplers, states, fields, light):
    a, b = samplers
    mask, fresh, gain, clock = fields
    x = (mask*a.noise + fresh*b.noise)*float(b.grid[0])
    prev = np.zeros_like(x)
    initial = fingerprint(x)
    trace = []
    for i, (blend, intensity) in enumerate(clock):
        begin = time.monotonic()
        # The place guides composition, the full portrait caption finishes detail.
        index = 2 if i < 16 else 1
        x, prev = advance(host, b, index, i, x, prev)
        raw = fingerprint(x)
        if blend:
            # Use the current predictor and its multistep history at equal sigma.
            # The lamp is an absolute target, not accumulated at every iteration.
            w = mask*float(blend)
            offset = light*gain*float(intensity)
            x = x*(1-w) + (states[i,0:1]+offset)*w
            prev = prev*(1-w) + (states[i,1:2]+offset)*w
        if i == 15:
            checkpoint = x.copy(), prev.copy()
        trace.append(dict(step=i+1, context=index, projection=float(blend), raw=raw,
                          state=fingerprint(x), seconds=time.monotonic()-begin))
    return x, dict(initial=initial, trace=trace), checkpoint


def shoot(a, specs, tmp):
    begin = time.monotonic()
    ids, samplers, proofs = [], [], []
    for spec in specs:
        task = parse_job(spec)
        task.nex = a.nex
        ctx, proof = contexts(task, a.weights/'tokenizer', tmp)
        if not ids:
            ids.append(ctx[0])
        require(ids[0] == ctx[0], 'incompatible negative context')
        ids.append(ctx[1])
        proofs.extend(proof)
        if len(samplers) < 2:
            samplers.append(Sampler(task, tmp))
    sig = signature(a.backend, specs[0], samplers[0], proofs[0], a.nex)
    states = replay(a.reuse, sig) if a.reuse else None
    paths = verified(a.weights)
    a.out.mkdir(exist_ok=False)
    host = MetalHost(paths, ids) if a.backend == 'metal' else TorchHost(paths, ids, a.backend)
    if states is None:
        states = prepare(host, samplers[0], sig, a.out)
    component, eye, outline = locate(host, states, specs[0], a.nex, a.out)
    light = exposure(samplers[0], a.side)
    trials = {'scene': component}
    pictures = ['estimate.png', 'component.png']
    if a.compare:
        geometry = np.zeros_like(component)
        cv2.fillPoly(geometry, [np.rint(outline).astype(np.int32)], 1)
        trials['geometry'] = geometry
        x, prev = states[-1,0:1].copy(), states[-1,1:2].copy()
        for i in range(16,20):
            x, prev = advance(host, samplers[0], 0, i, x, prev)
        Image.fromarray(rgb8(host.decode(x)[0])).save(a.out/'day.png')
        pictures.append('day.png')
    results = {}
    turn = None
    for name, cover in trials.items():
        fields = controls(a.nex, tmp, cover, eye)
        x, result, checkpoint = background(host, samplers, states, fields, light)
        result.update(field=fingerprint(fields[0]), cells=int((fields[0] == 1).sum()))
        lighting = np.zeros_like(x)
        if a.luna:
            from orilla_moon import illuminate
            lighting, result['moon'] = illuminate(a, tmp, eye, host, x, fields[0])
            x = x+lighting
        results[name] = result
        Image.fromarray(rgb8(host.decode(x)[0])).save(a.out/(name+'.png'))
        pictures.append(name+'.png')
        if a.giro and name == 'scene':
            from orilla_film import render
            turn = render(a, tmp, host, samplers[1], eye, checkpoint, x, lighting)
    unet = (0 if a.reuse else 16) + (4 if a.compare else 0) + sum(len(q['trace']) for q in results.values())
    if turn:
        unet += turn['unet']
    require(unet == a.budget, 'unexpected call count')
    sources = ['orilla.nex','orilla_scene.py','dupla.py','dupla_light.nex','depth_take.py',
               '../casting/fit.nex','../casting/fit.py','../casting/contour.py','orilla_moon.nex','orilla_moon.py']
    receipt = dict(version='nex-orilla/1', specs=specs, proof=proofs, actor=sig,
                   side=a.side, eye=eye, moon=a.luna, unet=unet, reused=bool(a.reuse), turn=turn,
                   prefix=fingerprint(states), noise=fingerprint(samplers[1].noise),
                   sources={s: digest(HERE/s) for s in sources}, fit=digest(a.out/'fit.json'),
                   images={n:digest(a.out/n) for n in pictures}, results=results,
                   rss_bytes=rss(), host=host.stats(), seconds=time.monotonic()-begin)
    publish(a.out/'orilla.json', receipt)
    return receipt
