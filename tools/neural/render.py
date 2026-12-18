"""Offline text-to-image beta. Use only trusted local NEX builds and pinned weights."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'tests'))
from sd15_prompt_input import tokenize_prompt
from sd15_spatial_check import digest, SHA as UNET_SHA
from clip_sd15_check import SHA as CLIP_SHA
from taesd_check import SHA as DECODER_SHA

WEIGHTS = {'clip-sd15': CLIP_SHA, 'sd15-unet': UNET_SHA, 'taesd_decoder': DECODER_SHA}


def verified(folder):
    paths = {}
    for name, expected in WEIGHTS.items():
        path = folder / (name + '.safetensors')
        if digest(path) != expected:
            raise ValueError('checkpoint mismatch: ' + name)
        paths[name] = path
    return paths


def vector(line, count):
    if not (line.startswith(b'[') and line.endswith(b']')):
        raise ValueError('bad NEX array')
    values = np.fromstring(line[1:-1], sep=' ')
    if values.size != count or not np.isfinite(values).all():
        raise ValueError('bad NEX values')
    return values


class Sampler:
    def __init__(self, args, tmp):
        self.tmp = tmp
        self.cmd = [str(args.nex.resolve()), 'run', str(HERE / 'sample.nex')]
        self.params = [args.width, args.height, args.steps, args.seed, args.guidance, args.rescale]
        self.shape = (1, args.height // 8, args.width // 8, 4)
        self.n = math.prod(self.shape)
        grid, times, noise = self.run(0)
        self.grid = vector(grid, args.steps + 1)
        self.times = vector(times, args.steps)
        self.noise = vector(noise, self.n).reshape(self.shape).astype('<f4')

    def run(self, mode, *extra):
        return subprocess.check_output(
            self.cmd + list(map(str, [mode, *self.params, *extra])), cwd=self.tmp,
            env=dict(os.environ, NEX_NO_UPDATE='1'), timeout=120).splitlines()

    def step(self, i, x, epsilon, prev):
        data = np.concatenate([x, epsilon, prev]).astype('<f4')
        if data.shape != (4, *self.shape[1:]) or not np.isfinite(data).all():
            raise ValueError('invalid prediction or state')
        data.tofile(self.tmp / 'step.f32')
        return [vector(line, self.n).reshape(self.shape).astype('<f4') for line in self.run(1, i)]


def render(args, tmp):
    start = time.monotonic()
    os.environ['NEX_NO_UPDATE'] = '1'
    for name in ('prompt', 'negative'):
        (tmp / name).write_bytes(getattr(args, name).encode('ascii'))
    tok = args.weights / 'tokenizer'
    pos, neg, proof = tokenize_prompt(args.nex, tmp / 'prompt', tmp / 'negative',
                                      tok / 'vocab.json', tok / 'merges.txt', 120)
    sampler = Sampler(args, tmp)
    paths = verified(args.weights)
    import mlx.core as mx
    from sd15_mlx import Clip, UNet, Decoder
    if not mx.metal.is_available():
        raise RuntimeError('Apple Metal required for this beta')
    mx.set_cache_limit(256 << 20)
    context = Clip(paths['clip-sd15'])(mx.array([neg, pos])).astype(mx.float16)
    mx.eval(context)
    unet = UNet(paths['sd15-unet'])
    x = sampler.noise * float(sampler.grid[0])
    prev = np.zeros_like(x)
    timings = []
    for i, t in enumerate(sampler.times):
        begin = time.monotonic()
        z = mx.array(x / math.hypot(1, sampler.grid[i]))
        eps = np.array(unet(mx.concatenate([z, z]), float(t), context))
        middle = time.monotonic()
        x, prev = sampler.step(i, x, eps, prev)
        end = time.monotonic()
        timings.append(dict(unet_s=middle-begin, sampler_s=end-middle))
        print(f'{i+1}/{args.steps}  model {middle-begin:.3f}s  sampler {end-middle:.3f}s', flush=True)
    del unet
    rgb = np.array(Decoder(paths['taesd_decoder'])(mx.array(x)))
    if not np.isfinite(rgb).all():
        raise ValueError('invalid decoder output')
    np.rint(np.clip(rgb, 0, 1) * 255).astype('uint8').tofile(tmp / 'decoded.rgb')
    sampler.run(2)
    png = tmp / 'image.png'
    from importlib.metadata import version
    result = dict(mlx=version('mlx'), numpy=np.__version__, python=sys.version.split()[0],
                  sources={f.name: digest(f) for f in (HERE/'sample.nex', HERE/'render.py', HERE/'sd15_mlx.py')},
                  version='nex-neural/1', backend='mlx-metal', device=mx.device_info()['device_name'],
                  model='SD1.5 + TAESD', weights=WEIGHTS, tokenizer=proof,
                  solver='DPM++ 2M Karras', prompt=args.prompt, negative=args.negative,
                  seed=args.seed, steps=args.steps, guidance=args.guidance, rescale=args.rescale,
                  width=args.width, height=args.height, initial_state='im_noise',
                  noise_sha256=hashlib.sha256(sampler.noise.tobytes()).hexdigest(),
                  png_sha256=digest(png), nex_sha256=digest(args.nex),
                  elapsed_s=time.monotonic()-start, mlx_peak_bytes=mx.get_peak_memory(),
                  timings=timings)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'image.png').write_bytes(png.read_bytes())
    (args.out / 'receipt.json').write_text(json.dumps(result, indent=2) + '\n')
    print(result['png_sha256'], result['elapsed_s'], result['mlx_peak_bytes'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nex', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--prompt', required=True)
    p.add_argument('--negative', default='')
    p.add_argument('--width', type=int, default=512)
    p.add_argument('--height', type=int, default=512)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--rescale', type=float, default=0., help='guidance rescale, 0 disables')
    p.add_argument('--guidance', type=float, default=6.5)
    args = p.parse_args()
    if not 0 <= args.rescale <= 1 or not 0 <= args.guidance <= 20:
        p.error('expected rescale 0..1, guidance 0..20')
    if not __debug__ or not args.prompt.strip() or args.out.exists():
        p.error('require Python without -O, a prompt and a fresh output directory')
    with tempfile.TemporaryDirectory(prefix='nex-neural-') as tmp:
        render(args, Path(tmp))


if __name__ == '__main__':
    main()
