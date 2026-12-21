"""Dupla. Two centered portraits from text and noise, with a common solver clock."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

from depth_keys import publish, rss
from depth_take import rgb8
from render import HERE, Sampler, WEIGHTS, digest, vector, verified
from worker import MetalHost, TorchHost, contexts, parse_job, require

NEGATIVE = ('child, profile, looking away, hands, hat, glasses, group, cropped face, teeth, '
            'deformed eyes, closed eyes, anime, text, watermark, monochrome, makeup, face paint, '
            'heavy contrast, grain, oversaturated, green cast, neon eyes')
DAY = 'direct gaze, diffuse daylight'


def jobs(person, first, second, seeds, steps):
    require(person.strip() and first.strip() and second.strip() and first != second,
            'specify a subject and two different scenes')
    require(len(seeds) == 2 and seeds[0] != seeds[1] and 10 <= steps <= 32, 'distinct seeds and 10..32 steps')
    specs = []
    for seed, scene in zip(seeds, (first, second)):
        prompt = f'natural color photograph, {person}, head and shoulders, {scene}, 85mm lens'
        spec = dict(prompt=prompt, negative=NEGATIVE, seed=seed, steps=steps,
                    width=512, height=512, guidance=6.5, regions=[])
        parse_job(spec)
        specs.append(spec)
    return specs


def fingerprint(field):
    return hashlib.sha256(field.astype('<f4').tobytes()).hexdigest()


def project(sampler, step, light, first, second):
    pair = np.concatenate([first, second]).astype('<f4')
    require(pair.shape == (2, 64, 64, 4) and np.isfinite(pair).all(), 'expected two finite fields')
    pair.tofile(sampler.tmp / 'dupla.f32')
    raw = subprocess.check_output(
        [sampler.cmd[0], 'run', str(HERE / 'dupla.nex'), str(step), str(len(sampler.times)), str(light)],
        cwd=sampler.tmp, timeout=120)
    return vector(raw.strip(), sampler.n).reshape(sampler.shape).astype('<f4')


def exposure(sampler, side):
    if not side:
        return np.zeros_like(sampler.noise)
    raw = subprocess.check_output(
        [sampler.cmd[0], 'run', str(HERE / 'dupla_light.nex'), str(side)],
        cwd=sampler.tmp, timeout=120)
    return vector(raw.strip(), sampler.n).reshape(sampler.shape).astype('<f4')


def evolve(host, samplers, light, compare, fork, side):
    a, b = samplers
    shared = project(b, 0, light, a.noise, b.noise)
    field = exposure(b, side)
    # The model still refines the effect. Never touch the final RGB image.
    end = (len(a.times)*17 - 1)//20
    begin_light = max(fork, len(a.times)*2//5)
    increment = field / (end - begin_light)
    independent = {'day': a.noise}
    if compare:
        independent['free'] = b.noise
    states = {name: (z * float(a.grid[0]), np.zeros_like(z)) for name, z in independent.items()}
    initial = {name: fingerprint(v[0]) for name, v in states.items()}
    trace = []
    for i, t in enumerate(a.times):
        begin = time.monotonic()
        if i == fork:
            # Fix framing before changing prompts. Exchange only a fraction
            # of the initial noise term at this sigma. No complete portrait
            # or previous file is used as an input. Both branches start alike.
            x, prev = states['day']
            x = x + float(b.grid[i]*.22)*(shared - a.noise)
            states['pair'] = x, prev
            initial['pair'] = fingerprint(x)
            if compare:
                states['start'] = x, prev
                initial['start'] = fingerprint(x)
                if side:
                    states['plain'] = x, prev
                    initial['plain'] = fingerprint(x)
        updates = {}
        for name, (x, prev) in states.items():
            index = int(name != 'day')
            eps = host.predict(x / math.hypot(1, a.grid[i]), index, float(t))
            updates[name] = samplers[index].step(i, x, eps, prev)
        # Both streams have advanced. Project the next latent AND the clean
        # history of the multistep solver. The final iterations are independent.
        active = i >= fork and (i + 1) * 20 < 17 * len(a.times)
        before = fingerprint(updates['pair'][0]) if i >= fork else None
        if active:
            for key in ('pair', 'plain'):
                if key in updates:
                    updates[key] = tuple(project(b, i + 1, light, u, v)
                                         for u, v in zip(updates['day'], updates[key]))
        lit = bool(side and begin_light <= i < end)
        if lit:
            x, history = updates['pair']
            updates['pair'] = x + increment, history
        states = updates
        trace.append(dict(step=i+1, projected=active, lit=lit, raw_pair=before,
                          states={k: fingerprint(v[0]) for k, v in states.items()},
                          seconds=time.monotonic()-begin))
        print(f'{i+1}/{len(a.times)} {trace[-1]["seconds"]:.3f}s', flush=True)
    return states, trace, initial


def run(args, tmp):
    begin = time.monotonic()
    specs = jobs(args.subject, args.first, args.second, args.seeds, args.steps)
    require(0 <= args.light <= 1, 'light must be in [0,1]')
    require(1 <= args.fork <= args.steps // 2, 'fork must be in the first half')
    args.out.mkdir(parents=True, exist_ok=False)
    paths = verified(args.weights)
    samplers, ids, proofs = [], [], []
    for spec in specs:
        task = parse_job(spec)
        task.nex = args.nex.resolve()
        ctx, proof = contexts(task, args.weights / 'tokenizer', tmp)
        if not ids:
            ids.append(ctx[0])
        require(ids[0] == ctx[0], 'incompatible negative tokens')
        ids.append(ctx[1])
        proofs.extend(proof)
        samplers.append(Sampler(task, tmp))
    host = MetalHost(paths, ids) if args.backend == 'metal' else TorchHost(paths, ids, args.backend)
    states, trace, noise = evolve(host, samplers, args.light, args.compare, args.fork, args.side)
    images = {}
    for name, (latent, _) in states.items():
        file = args.out / (name + '.png')
        Image.fromarray(rgb8(host.decode(latent)[0])).save(file)
        images[name] = digest(file)
    source = ['dupla.nex', 'dupla_light.nex', 'dupla.py', 'worker.py', 'render.py', 'sample.nex',
              'depth_keys.py', 'depth_take.py', 'sd15_mlx.py' if args.backend == 'metal' else 'sd15_torch.py']
    receipt = dict(version='nex-dupla/1', backend=args.backend, host=host.stats(),
                   jobs=specs, weights=WEIGHTS, tokenizer=proofs, light=args.light,
                   sources={s: digest(HERE / s) for s in source}, nex_sha256=digest(args.nex),
                   independent_noise=[fingerprint(s.noise) for s in samplers], initial=noise,
                   fork=args.fork, side=args.side, trace=trace, images=images, unet=sum(len(row['states']) for row in trace),
                   seconds=time.monotonic()-begin, rss_bytes=rss())
    publish(args.out / 'dupla.json', receipt)
    print(f'{len(images)} portraits, {receipt["unet"]} U-Net calls, {receipt["seconds"]:.2f}s')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('subject')
    p.add_argument('second', help='direction for the second portrait')
    p.add_argument('--first', default=DAY)
    p.add_argument('--seeds', nargs=2, type=int, default=[5957, 5581])
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--side', type=int, choices=(-1, 0, 1), default=0, help='night key, image left or right')
    p.add_argument('--fork', type=int, default=6, help='number of shared framing steps')
    p.add_argument('--light', type=float, default=1., help='fraction of local mean difference retained')
    p.add_argument('--compare', action='store_true', help='also render controls including the unlit pair when using --side')
    p.add_argument('--backend', required=True, choices=('metal', 'cpu', 'cuda'))
    for name in ('nex', 'weights', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    if not __debug__:
        p.error('enable assertions')
    os.environ['NEX_NO_UPDATE'] = '1'
    with tempfile.TemporaryDirectory(prefix='nex-dupla-') as tmp:
        run(args, Path(tmp))


if __name__ == '__main__':
    main()
