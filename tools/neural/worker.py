"""Portable, explicit SD 1.5 worker. No network or source-image input."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from render import HERE, WEIGHTS, digest, np, Sampler, tokenize_prompt, vector, verified


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(x, lo, hi, multiple=1):
    return type(x) is int and lo <= x <= hi and x % multiple == 0


def parse_job(raw):
    fields = {'prompt', 'negative', 'seed', 'width', 'height', 'steps', 'guidance', 'regions'}
    require(type(raw) is dict and set(raw) - {"protect"} == fields, 'expected exactly ' + str(sorted(fields)))
    a = SimpleNamespace(**raw)
    require(integer(a.seed, 1, 2147483646) and integer(a.steps, 2, 50), 'seed or steps')
    require(integer(a.width, 64, 768, 64) and integer(a.height, 64, 768, 64)
            and a.width*a.height <= 393216, 'dimensions')
    require(type(a.guidance) in (float, int) and 0 <= a.guidance <= 20, 'guidance')
    require(type(a.regions) is list and len(a.regions) <= 6, 'up to six independent regions')
    a.auto_features = raw.get('protect') == 'features'
    require(not a.auto_features or a.regions, 'feature protection requires regions')
    a.protect = [] if a.auto_features else raw.get('protect', [])
    require(type(a.protect) is list and len(a.protect) <= 8, 'protect expects up to eight rectangles')
    for rect in a.protect:
        require(type(rect) is list and len(rect) == 4
                and all(integer(v, 0, 768) for v in rect)
                and 0 < rect[2] <= a.width-rect[0] and 0 < rect[3] <= a.height-rect[1],
                'invalid protected rectangle')
    texts = [a.prompt, a.negative]
    grid_max = 14.614641229333644
    grid_min = 0.029167158151721106
    for r in a.regions:
        require(type(r) is dict and set(r) == {'box','prompt','seed','restart'}, 'region fields')
        require(type(r['box']) is list and len(r['box']) == 3, 'box')
        x, y, n = r['box']
        require(integer(n, 128, 288, 32) and integer(x, 0, a.width-n, 8)
                and integer(y, 0, a.height-n, 8), 'invalid region bounds')
        require(integer(r['seed'], 1, 2147483646) and integer(r['restart'], 1, a.steps-2),
                'invalid region seed or restart')
        f = r['restart']/(a.steps-1)
        require(((1-f)*grid_max**(1/7)+f*grid_min**(1/7))**7 <= 3, 'restart too early')
        texts.append(r['prompt'])
    for i, text in enumerate(texts):
        require(type(text) is str and text.isascii() and len(text) <= 256
                and (i == 1 or text.strip()) and all(32 <= ord(c) <= 126 and c not in '<>&'
                                                   for c in text), 'expected printable ASCII prompt')
    a.rescale = 0.
    return a


class TorchHost:
    def __init__(self, paths, ids, device, adapt=None, adapt_decoder=None):
        import torch
        from sd15_torch import Clip, UNet, Decoder
        require(device == 'cpu' or torch.cuda.is_available(), 'CUDA unavailable')
        self.torch = torch
        self.device = device
        torch.set_num_threads(min(4, torch.get_num_threads()))
        encoder = Clip(paths['clip-sd15'], device)
        self.ctx = [encoder(torch.tensor([ids[0], pos], device=device)) for pos in ids[1:]]
        del encoder
        model = adapt(UNet) if adapt else UNet
        self.model = model(paths['sd15-unet'], device)
        decoder = adapt_decoder(Decoder) if adapt_decoder else Decoder
        self.decoder = decoder(paths['taesd_decoder'], device)

    def predict(self, z, index, t):
        x = self.torch.from_numpy(z).to(self.device)
        ctx = self.ctx[index]
        return self.model(x.expand(2, -1, -1, -1), t, ctx).cpu().numpy()

    def decode(self, x):
        return self.decoder(self.torch.from_numpy(x).to(self.device)).cpu().numpy()

    def stats(self):
        d = dict(torch=str(self.torch.__version__), threads=self.torch.get_num_threads())
        if self.device == 'cuda':
            d.update(gpu=self.torch.cuda.get_device_name(), cuda_peak_bytes=self.torch.cuda.max_memory_allocated())
        return d


class MetalHost:
    def __init__(self, paths, ids, adapt=None, adapt_decoder=None):
        import mlx.core as mx
        from sd15_mlx import Clip, UNet, Decoder
        require(mx.metal.is_available(), 'Metal unavailable')
        self.mx = mx
        mx.set_cache_limit(256 << 20)
        encoder = Clip(paths['clip-sd15'])
        self.ctx = [encoder(mx.array([ids[0], pos])).astype(mx.float16) for pos in ids[1:]]
        mx.eval(self.ctx)
        model = adapt(UNet) if adapt else UNet
        self.model = model(paths['sd15-unet'])
        decoder = adapt_decoder(Decoder) if adapt_decoder else Decoder
        self.decoder = decoder(paths['taesd_decoder'])

    def predict(self, z, index, t):
        mx = self.mx
        v = mx.array(z)
        ctx = self.ctx[index]
        return np.array(self.model(mx.concatenate([v, v]), t, ctx))

    def decode(self, x):
        return np.array(self.decoder(self.mx.array(x)))

    def stats(self):
        from importlib.metadata import version
        return dict(mlx=version('mlx'), mlx_peak_bytes=self.mx.get_peak_memory(),
                    device=self.mx.device_info()['device_name'])


def contexts(a, folder, tmp):
    (tmp/'negative').write_bytes(a.negative.encode('ascii'))
    neg = None
    positives, proofs = [], []
    for prompt in [a.prompt] + [r['prompt'] for r in a.regions]:
        (tmp/'prompt').write_bytes(prompt.encode('ascii'))
        pos, neg, proof = tokenize_prompt(a.nex, tmp/'prompt', tmp/'negative',
                                         folder/'vocab.json', folder/'merges.txt', 120)
        positives.append(pos)
        proofs.append(proof)
    return [neg, *positives], proofs


def denoise(host, sampler, index, start, x, mask=None):
    prev = np.zeros_like(x)
    if mask is not None:
        anchor = x - float(sampler.grid[start]) * sampler.noise
    times = []
    for i in range(start, len(sampler.times)):
        begin = time.monotonic()
        z = x / math.hypot(1, sampler.grid[i])
        eps = host.predict(z, index, float(sampler.times[i]))
        middle = time.monotonic()
        if i == start and i > 0:
            # A local restart has no previous estimate. Setting prev to the
            # current clean prediction resets 2M to first order for this step.
            _, prev = sampler.step(i, x, eps, prev)
        x, prev = sampler.step(i, x, eps, prev)
        if mask is not None:
            # Re-inject the original latent at the NEXT noise level. The solver
            # history remains a clean estimate, not a noisy sample.
            keep = anchor + float(sampler.grid[i+1]) * sampler.noise
            x = mask*x + (1-mask)*keep
            prev = mask*prev + (1-mask)*anchor
        times.append([middle-begin, time.monotonic()-middle])
        print(f'pass {index} step {i+1} / {len(sampler.times)} {time.monotonic()-begin:.3f}s', flush=True)
    rgb = host.decode(x)
    require(np.isfinite(rgb).all(), 'decoder non-finite')
    pixels = np.rint(np.clip(rgb, 0, 1)*255).astype('uint8')
    return x, pixels, times


def detail(a, tmp, mode, region, sigma):
    return subprocess.check_output(
        [str(a.nex), 'run', str(HERE/'detail.nex'), *map(str, [
            mode, a.width, a.height, *region['box'], region['seed'], sigma])],
        cwd=tmp, timeout=120)


def run(opts, job, tmp):
    begin = time.monotonic()
    a = parse_job(job)
    if a.auto_features:
        require(getattr(opts,'landmarks',None) and opts.landmarks.is_file(),
                'feature protection requires an explicit landmark observer')
    a.nex = opts.nex.resolve()
    ids, proofs = contexts(a, opts.weights/'tokenizer', tmp)
    sampler = Sampler(a, tmp)
    paths = verified(opts.weights)
    metal = opts.backend == 'metal'
    host = MetalHost(paths, ids) if metal else TorchHost(paths, ids, opts.backend)
    x, pixels, times = denoise(host, sampler, 0, 0, sampler.noise * float(sampler.grid[0]))
    pixels.tofile(tmp/'decoded.rgb')
    sampler.run(2)
    (tmp/'decoded.rgb').rename(tmp/'canvas.rgb')
    x.tofile(tmp/'base.f32')
    def record(path, times, start):
        return dict(file=path.name, sha256=digest(path), steps=len(times),
                    elapsed_s=time.monotonic()-start, model_s=sum(t[0] for t in times),
                    sampler_s=sum(t[1] for t in times))
    outputs = [record(tmp/'image.png', times, begin)]
    if a.auto_features:
        from features import resolve
        from pose import observe
        observation = observe(opts.landmarks,[tmp/'image.png'])[0]
        face = {'faces':observation['faces']}
        a.protect = resolve(face,a.width,a.height)
    if a.protect:
        (tmp/'locks.json').write_text(json.dumps(a.protect))
    for i, r in enumerate(a.regions, 1):
        start = time.monotonic()
        size = r['box'][2]*2
        sub = Sampler(SimpleNamespace(**{**vars(a), 'width':size, 'height':size,
                                         'seed':r['seed']}), tmp)
        k = r['restart']
        sigma = float(sub.grid[k])
        data = detail(a, tmp, 0, r, sigma)
        patch = vector(data.strip(), sub.n).reshape(sub.shape).astype('<f4')
        mask = None
        if a.protect:
            raw = detail(a, tmp, 2, r, sigma)
            mask = vector(raw.strip(), sub.n//4).astype('<f4').reshape(*sub.shape[:3], 1)
        _, rgb, times = denoise(host, sub, i, k, patch, mask)
        rgb.tofile(tmp/'patch.rgb')
        detail(a, tmp, 3 if a.protect else 1, r, sigma)
        dest = tmp/f'region-{i}.png'
        (tmp/'detail.png').rename(dest)
        outputs.append(dict(record(dest, times, start), sigma=sigma))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    sources = ['sample.nex', 'render.py', 'detail.nex', 'worker.py',
               'sd15_mlx.py' if metal else 'sd15_torch.py']
    receipt = dict(version='nex-neural-detail/1', backend=opts.backend, **host.stats(),
                   os=platform.system(), arch=platform.machine(), python=platform.python_version(),
                   numpy=np.__version__, source_sha256={f:digest(HERE/f) for f in sources},
                   nex_sha256=digest(a.nex), weights=WEIGHTS, job=job, tokenization=proofs,
                   noise_sha256=hashlib.sha256(sampler.noise.tobytes()).hexdigest(),
                   latent_sha256=digest(tmp/'base.f32'), outputs=outputs,
                   elapsed_s=time.monotonic()-begin,
                   process_rss_bytes=rss if sys.platform == 'darwin' else rss*1024)
    if a.auto_features:
        receipt['features'] = dict(frame=face, boxes=a.protect, observer_sha256=digest(opts.landmarks))
        receipt['source_sha256'].update({f:digest(HERE/f) for f in ('features.py','pose.py')})
    opts.out.mkdir(exist_ok=False, parents=True)
    for item in outputs:
        shutil.copyfile(tmp/item['file'], opts.out/item['file'])
    (opts.out/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['cpu','cuda','metal'], required=True)
    for field in ('nex', 'weights', 'job', 'out'):
        p.add_argument('--'+field, type=Path, required=True)
    p.add_argument('--landmarks', type=Path, help='trusted local observer for protect=features')
    opts = p.parse_args()
    if not __debug__ or opts.out.exists() or opts.job.stat().st_size > 8192:
        p.error('enable assertions, use fresh output and a job of at most 8192 bytes')
    os.environ['NEX_NO_UPDATE'] = '1'
    with tempfile.TemporaryDirectory(prefix='nex-worker-') as d:
        run(opts, json.loads(opts.job.read_bytes()), Path(d))


if __name__ == '__main__':
    main()
