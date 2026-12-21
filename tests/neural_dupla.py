"""Independent NumPy oracle for the two-field projection, without model assets."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

SOURCE = Path(__file__).resolve().parents[1]/'tools/neural/dupla.nex'
SHAPE = (64, 64, 4)


def ease(t):
    t = np.clip(t, 0., 1.)
    return 3*t**2 - 2*t**3


def oracle(pair, step, steps, light):
    a, b = pair.astype(np.float64)
    y, x = np.indices(SHAPE[:2]) + .5
    m = ease((1 - np.hypot((x-32)/21, (y-28)/25)) / .38)[..., None]
    if step == 0:
        # A rotation of two independent Gaussian fields preserves variance.
        angle = np.arcsin(.992*m)
        return np.sin(angle)*a + np.cos(angle)*b
    # Dense, row-normalized averaging along each axis. Top rows have
    # fewer taps, and zeros beyond the array are never part of the mean.
    rows = np.arange(64)
    taps = np.abs(rows[:, None]-rows) <= 6
    average = taps / taps.sum(axis=1, keepdims=True)
    d = a-b
    local = np.stack([average @ c @ average.T for c in d.transpose(2, 0, 1)], axis=2)
    weight = .72 * m * ease((.85-step/steps)/.30)
    return (1-weight)*b + weight*(a-light*local)


def exercise(nex, mode, tmp):
    def run(raw, args):
        (tmp/'dupla.f32').write_bytes(raw)
        return subprocess.run([nex, mode, SOURCE, *map(str, args)], cwd=tmp,
                              env=dict(os.environ, NEX_NO_UPDATE='1'),
                              timeout=120, capture_output=True)

    rng = np.random.default_rng(250)
    pair = rng.standard_normal((2, *SHAPE)).astype('<f4')
    # A constant per-channel offset must vanish at light=1. The top
    # impulse also reaches the first partially active rows of the mask.
    flat = np.empty_like(pair)
    flat[0] = [1., .25, -.75, .5]
    flat[1] = [-.5, 0., .25, 1.]
    edge = np.zeros_like(pair)
    edge[0, 0, 32] = [2., -1., .5, -.25]
    cases = [(pair, 0, 10, 0.), (pair, 0, 32, 1.), (pair, 1, 10, 0.),
             (pair, 11, 20, 1.), (pair, 14, 20, .625), (pair, 17, 20, .8),
             (pair, 32, 32, 0.), (flat, 1, 20, 1.), (edge, 1, 20, 1.)]
    worst = 0.
    outputs = []
    for fields, step, steps, light in cases:
        args = (step, steps, light)
        p = run(fields.tobytes(), args)
        assert p.returncode == 0, (mode, args, p.stderr[-500:])
        line, = p.stdout.splitlines()
        assert line.startswith(b'[') and line.endswith(b']')
        got = np.asarray(line[1:-1].split(), dtype=np.float64).reshape(SHAPE)
        assert np.isfinite(got).all()
        want = oracle(fields, *args)
        np.testing.assert_allclose(got, want, atol=2e-6, rtol=0, err_msg=f'{mode} {args}')
        worst = max(worst, float(np.max(np.abs(got-want))))
        # Unaffected cells must survive the f32 boundary exactly.
        fixed = want == fields[1]
        np.testing.assert_array_equal(got[fixed].astype('<f4'), fields[1][fixed])
        outputs.append(got.astype('<f4').tobytes())
    assert outputs[0] == outputs[1]

    raw = pair.tobytes()
    invalid = [(raw, args) for args in
               [(-1, 20, 0), (21, 20, 0), (1.5, 20, 0), (0, 9, 0),
                (0, 33, 0), (0, 10.5, 0), (1, 20, -.01), (1, 20, 1.01)]]
    invalid.extend([(raw[:-1], (0, 20, 0)), (raw+b'\0', (1, 20, 0))])
    # Bad data outside the ellipse or after the fade is still invalid.
    for index, value, step in [(0, np.nan, 0), (-1, np.inf, 20), (1234, -np.inf, 1)]:
        damaged = pair.copy()
        damaged.flat[index] = value
        invalid.append((damaged.tobytes(), (step, 20, 1)))
    for i, (data, args) in enumerate(invalid):
        p = run(data, args)
        assert p.returncode > 0, (mode, 'did not reject cleanly', i, args, p.returncode)
    return outputs, dict(fields=len(cases), rejected=len(invalid), max_abs=worst)


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex', type=Path)
    nex = parser.parse_args().nex.resolve()
    reports = {}
    with tempfile.TemporaryDirectory(prefix='nex-dupla-test-') as folder:
        run, reports['run'] = exercise(nex, 'run', Path(folder))
        interp, reports['interpret'] = exercise(nex, 'interpret', Path(folder))
        assert run == interp, 'f32 outputs disagree between NEX engines'
    print(json.dumps(reports, sort_keys=True))


if __name__ == '__main__':
    main()
