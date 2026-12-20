"""CPU contract for the NEX sampler. No checkpoints or MLX required."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/neural'))
from render import Sampler, verified, vector


def check(exe, tmp, steps, guidance, rescale=0.):
    args = argparse.Namespace(nex=exe, width=128, height=64, steps=steps, seed=17, rescale=rescale, guidance=guidance)
    s = Sampler(args, tmp)
    alpha = np.cumprod(1 - np.linspace(np.sqrt(.00085), np.sqrt(.012), 1000)**2)
    training = np.sqrt(1 / alpha - 1)
    sigmas = np.linspace(training[-1]**(1/7), training[0]**(1/7), steps)**7
    times = np.interp(np.log(sigmas), np.log(training), np.arange(1000))
    np.testing.assert_allclose(s.grid, np.append(sigmas, 0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(s.times, times, rtol=1e-12, atol=1e-10)
    np.testing.assert_array_equal(s.noise, Sampler(args, tmp).noise)
    args.seed += 1
    assert not np.array_equal(s.noise, Sampler(args, tmp).noise)
    x = s.noise * float(sigmas[0])
    prev = np.zeros_like(x)
    rng = np.random.default_rng(123)
    for i, sigma in enumerate(sigmas):
        eps = rng.standard_normal((2, *s.shape[1:])).astype('f')
        next_x, clean = s.step(i, x, eps, prev)
        u, c = eps.astype('d')
        guided = (1-guidance)*u + guidance*c
        guided *= (1-rescale) + rescale * c.std()/guided.std()
        pred = x.astype('d') - sigma * guided
        expected = pred
        if i+1 < steps:
            h = np.log(sigma / sigmas[i+1])
            d = pred
            if i:
                r = np.log(sigmas[i-1]/sigma) / h
                d = pred + (pred-prev)/(2*r)
            expected = np.exp(-h) * x.astype('d') - np.expm1(-h)*d
        np.testing.assert_array_equal(clean, pred.astype('f'))
        np.testing.assert_array_equal(next_x, expected.astype('f'))
        x, prev = next_x, clean
    (tmp/'step.f32').write_bytes(b'broken')
    try:
        s.run(1, 0)
    except subprocess.CalledProcessError:
        pass
    else:
        raise AssertionError('truncated step accepted')


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        for steps, scale in [(2,0), (5,1), (9,6.5)]:
            check(Path(sys.argv[1]), tmp, steps, scale)
        check(Path(sys.argv[1]), tmp, 6, 7., 0.7)
        (tmp/'clip-sd15.safetensors').write_bytes(b'invalid')
        for func, args in [(verified, (tmp,)), (vector, (b'[nan]',1)), (vector, (b'[1]',2))]:
            try:
                func(*args)
            except ValueError:
                continue
            raise AssertionError('invalid input accepted')
    print('PASS NEX noise, times, CFG, first / multistep / terminal updates and failure cases')


if __name__ == '__main__':
    main()
