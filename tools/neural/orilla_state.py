"""The first sixteen steps of a text-only subject. Never read a final image."""
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from depth_keys import publish, seal
from dupla import HERE, WEIGHTS, digest, fingerprint, require, rgb8

sys.path.insert(0, str(HERE.parent/'casting'))
from fit import fit, silhouette
from contour import proposal

SHAPE = (16, 2, 64, 64, 4)


def signature(backend, task, sampler, proof, nex):
    driver = 'sd15_mlx.py' if backend == 'metal' else 'sd15_torch.py'
    code = ['orilla_state.py', 'sample.nex', 'render.py', 'worker.py', 'depth_keys.py', driver]
    return dict(version='nex-orilla-state/1', backend=backend, job=task, tokenizer=proof,
                nex=digest(nex), weights=WEIGHTS, noise=fingerprint(sampler.noise),
                sources={s: digest(HERE/s) for s in code})


def advance(host, sampler, index, i, x, history):
    z = x / math.hypot(1, sampler.grid[i])
    eps = host.predict(z, index, float(sampler.times[i]))
    return sampler.step(i, x, eps, history)


def prepare(host, sampler, signature, folder):
    x = sampler.noise * float(sampler.grid[0])
    history = np.zeros_like(x)
    states = np.empty(SHAPE, dtype='<f4')
    costs = []
    for i in range(16):
        start = time.monotonic()
        x, history = advance(host, sampler, 0, i, x, history)
        states[i] = np.concatenate([x, history])
        costs.append(time.monotonic()-start)
    require(np.isfinite(states).all(), 'non-finite prefix')
    seal(folder/'prefix.f32', states.tobytes())
    publish(folder/'prefix.json', dict(signature=signature, seconds=costs, sha256=fingerprint(states)))
    return states


def replay(folder, expected):
    require(not folder.is_symlink(), 'linked source')
    manifest, file = folder/'prefix.json', folder/'prefix.f32'
    require(not manifest.is_symlink() and not file.is_symlink() and manifest.is_file()
            and file.is_file() and manifest.stat().st_size <= 16384
            and file.stat().st_size == 4*math.prod(SHAPE), 'bad prefix size or link')
    obs = json.loads(manifest.read_bytes())
    require(set(obs) == {'signature','seconds','sha256'} and obs['signature'] == expected,
            'incompatible portrait, seed, model, engine or backend')
    data = file.read_bytes()
    require(len(data) == 4*math.prod(SHAPE) and hashlib.sha256(data).hexdigest() == obs['sha256'],
            'changed prefix')
    states = np.frombuffer(data, dtype='<f4').reshape(SHAPE)
    require(np.isfinite(states).all(), 'non-finite prefix')
    return states


def locate(host, states, spec, nex, folder):
    # DPM++'s clean estimate at step 16. Its RGB is used only to measure
    # occupancy and eye positions. No RGB input goes to either trajectory.
    file = folder/'estimate.png'
    pixels = rgb8(host.decode(states[-1,1:2])[0])
    Image.fromarray(pixels).save(file)
    fit_data = fit(nex, file, spec, spec['prompt'])
    rig = fit_data['rig']
    outline = silhouette(rig)
    component = proposal(pixels, rig, outline)
    require(component is not None, 'uncertain subject contour')
    a, b = rig['eyes']
    eye = [(a[0]+b[0])/2, (a[1]+b[1])/2, b[0]-a[0]]
    require(all(component[round(y),round(x)] for x,y,*_ in [a,b,rig['mouth']]),
            'invalid facial coverage')
    Image.fromarray(component*255).save(folder/'component.png')
    publish(folder/'fit.json', fit_data)
    return component, eye, outline
