"""CPU-only Faceta sampling oracle. No weights, portraits or rendering."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

NEURAL = Path(__file__).resolve().parents[1] / 'tools/neural'
sys.path.insert(0, str(NEURAL))
from faceta_detail import kernel, sample


def invoke(nex, tmp, script, args, mode='run', reject=False):
    proc = subprocess.run([nex, mode, NEURAL / script, *map(str, args)],
                          cwd=tmp, capture_output=True, timeout=60)
    if reject:
        assert proc.returncode > 0 and b'assertion failed' in proc.stderr, (args, proc)
        assert not proc.stdout, args
        return
    proc.check_returncode()
    return np.array([np.fromstring(line[1:-1], sep=' ')
                     for line in proc.stdout.splitlines()])


def phases(nex, tmp):
    table = kernel(nex, tmp)
    assert table.shape == (1025, 6) and table.dtype == np.float32
    np.testing.assert_array_equal(table[[0, -1]], np.eye(6)[[2, 3]])
    np.testing.assert_array_equal(table, table[::-1, ::-1])
    np.testing.assert_allclose(table.sum(axis=1), 1, rtol=0, atol=1e-6)
    # Independent Lanczos-3 reference, plus a weighted pair of negative
    # second differences. Infer the sole free gain from the halfway phase.
    u = np.linspace(0, 1, len(table))[:, None]
    x = np.arange(-2, 4) - u
    base = np.sinc(x) * np.sinc(x / 3)
    base /= base.sum(axis=1, keepdims=True)
    left = np.array([0, -1, 2, -1, 0, 0])
    correction = 4*u*(1-u) * ((1-u)*left + u*left[::-1])
    mid = len(table)//2
    gain = (table[mid] - base[mid]) @ correction[mid]
    assert gain > 0
    reference = base + gain * correction
    np.testing.assert_allclose(table, reference, rtol=0, atol=1e-7)
    step = np.abs(np.diff(table, axis=0)).sum(axis=1).max()
    assert step < 5 / (len(table)-1)
    np.testing.assert_array_equal(kernel(nex, tmp, 4096)[::4], table)
    for mode in ('run', 'interpret'):
        small = invoke(nex, tmp, 'faceta.nex', [64], mode)
        np.testing.assert_array_equal(small.astype('f'), table[::16])
    for n in (63, 64.5, 4097):
        invoke(nex, tmp, 'faceta.nex', [n], reject=True)
    return table, reference, float(gain), float(step)


def sampling(table, reference):
    # One impulse per channel reads out all six coefficients in order.
    n = len(table)-1
    u = 2 + np.arange(n+1)/n
    taps = np.eye(6, dtype='f')[None]
    np.testing.assert_array_equal(sample(taps, u, np.zeros_like(u), table), table)
    rng = np.random.default_rng(304)
    src = rng.uniform(-1, 1, (5, 13, 7)).astype('f')
    src[..., 0] = 1
    original = src.copy()
    y, x = np.indices(src.shape[:2])
    exact = sample(src, x.ravel(), y.ravel(), table)
    np.testing.assert_array_equal(exact, src.reshape(-1, 7))
    # Include phase ties, both sides of the integer seam and clipped borders.
    x = np.r_[-1, 0, .13, 4 + np.array([.5, 1.5, 2.5])/n,
              5 + np.array([-.25, 0, .25])/n, 11.91, 12, 13,
              rng.uniform(-1, 13, 256)]
    y = np.r_[-1, 4, 4.2, .25, .75, 3.9, 2, 2, 2, 3.5, 0, 5,
              rng.uniform(-1, 5, 256)]
    out = sample(src, x, y, table)
    assert out.shape == (len(x), 7) and out.dtype == np.float32
    np.testing.assert_array_equal(out[6:9], np.repeat(src[2, 5][None], 3, axis=0))
    np.testing.assert_allclose(out[:, 0], 1, rtol=0, atol=1e-6)
    padded = np.pad(src.astype(float), ((0, 1), (2, 3), (0, 0)), mode='edge')
    expected = []
    for a, b in zip(x.clip(0, 12), y.clip(0, 4)):
        i, j = int(a), int(b)
        patch = padded[j:j+2, i:i+6]
        row = (1-b+j)*patch[0] + (b-j)*patch[1]
        expected.append(reference[round((a-i)*n)] @ row)
    np.testing.assert_allclose(out, expected, rtol=0, atol=5e-7)
    np.testing.assert_allclose(sample(src[:, ::-1], 12-x, y, table), out,
                               rtol=0, atol=5e-7)
    for c in range(7):
        single = sample(src[..., c:c+1], x, y, table)
        np.testing.assert_array_equal(single[:, 0], out[:, c])
    np.testing.assert_array_equal(src, original)
    # A pure quarter-cycle tone with independent sine and cosine channels.
    tone = np.exp(0.5j*np.pi*np.arange(7))
    signal = np.column_stack((tone.real, tone.imag))[None].astype('f')
    z = sample(signal, u, np.zeros_like(u), table)
    np.testing.assert_allclose(z[:, 0] + 1j*z[:, 1], reference @ tone[:6],
                               rtol=0, atol=5e-7)
    return float(np.max(np.abs(out-expected)))


def plate(nex, tmp):
    args = [256, 208, 96, 256, 304, 48]
    mask = invoke(nex, tmp, 'faceta_plate.nex', args)
    assert mask.shape == (128, 128) and mask.min() == 0 and mask.max() == 1
    np.testing.assert_array_equal(mask, mask[:, ::-1])
    np.testing.assert_array_equal(mask, invoke(nex, tmp, 'faceta_plate.nex', args, 'interpret'))
    y, x = np.indices(mask.shape) * 4 + 2
    eyes = (abs(abs(x-256)-48) <= 32) & (abs(y-208) <= 24)
    lips = (abs(x-256) <= 60) & (abs(y-304) <= 24)
    assert not mask[eyes | lips].any()
    assert not mask[(abs(x-256) >= 120) | (abs(y-208) >= 152)].any()
    assert np.all(mask[(abs(x-256) <= 16) & (abs(y-132) <= 8)] == 1)
    assert ((mask > 0) & (mask < 1)).any()
    # The mouth can move independently of the centered eye pair.
    offset = invoke(nex, tmp, 'faceta_plate.nex', [256, 208, 96, 296, 288, 20])
    moved = (abs(x-296) <= 24) & (abs(y-288) <= 22)
    assert not offset[moved | eyes].any()
    exposed = (abs(x-224) <= 12) & (abs(y-288) <= 8)
    assert np.all(offset[exposed] > 0) and not mask[exposed].any()
    for index, value in [(0, 63), (1, 449), (2, 31), (2, 193), (3, 309),
                         (4, 208), (4, 400), (5, 17), (5, 77)]:
        bad = args.copy()
        bad[index] = value
        invoke(nex, tmp, 'faceta_plate.nex', bad, reject=True)
    return int((mask > 0).sum())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex', type=Path)
    nex = parser.parse_args().nex.resolve()
    with tempfile.TemporaryDirectory(prefix='faceta-sampling-') as tmp:
        table, reference, gain, step = phases(nex, tmp)
        print(json.dumps(dict(phases=len(table), gain=gain, max_step_l1=step,
                              max_abs_error=sampling(table, reference),
                              support_cells=plate(nex, tmp)), allow_nan=False))
