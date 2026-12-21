"""Independent coverage, eye light and 20-step clock check. No model assets."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

PROGRAM = Path(__file__).resolve().parents[1]/'tools/neural/orilla.nex'
ATOL = 1e-10


def smooth(t):
    z = np.clip(t, 0., 1.)
    return 3*z**2 - 2*z**3


def oracle(cover, cx, cy, distance):
    p = cover.astype(np.float64)/64
    # Replication assigns the missing quarter to the same boundary cell.
    kernel = (2*np.eye(64) + np.eye(64, k=1) + np.eye(64, k=-1))/4
    kernel[0, 0] = kernel[-1, -1] = .75
    blurred = kernel @ p @ kernel.T
    mask = smooth((.55*p + .45*blurred - .22)/.62)
    # Two independent Gaussian profiles, with the nearer eye taking priority.
    y, x = np.mgrid[4:512:8, 4:512:8]
    radius = np.minimum.reduce([
        np.hypot((x-u)/(.38*distance), (y-cy)/(.26*distance))
        for u in (cx-distance/2, cx+distance/2)])
    light = .72 - .25*np.exp(-radius**2)
    steps = np.arange(1, 21)
    clock = np.column_stack((smooth((17-steps)/3), smooth((steps-6)/8)))
    return mask, np.sqrt((1-mask)*(1+mask)), light, clock


def exercise(exe, mode, root):
    def run(data, eyes):
        (root/'cover.u8').write_bytes(data)
        return subprocess.run([exe, mode, PROGRAM, *map(str, eyes)], cwd=root,
                              env=dict(os.environ, NEX_NO_UPDATE='1'), timeout=60,
                              capture_output=True)

    eyes = (256, 196, 104)
    rng = np.random.default_rng(251)
    uneven = rng.integers(0, 65, (64, 64), dtype=np.uint8)
    # Test every edge separately. Wrapping to the opposite side or padding
    # with zeros changes masks here even after the easing function.
    edges = np.full((64, 64), 33, np.uint8)
    edges[0], edges[-1] = 16, 49
    edges[:, 0], edges[:, -1] = 45, 23
    rank_one = np.outer(np.arange(64)%9, np.arange(63, -1, -1)%9).astype(np.uint8)
    low = np.ones((64, 64), np.uint8)
    low[0, -1] += 1
    cases = [(edges, eyes), (edges[:, ::-1], (179.125, 220.5, 91.75)),
             (rank_one, (64, 448, 32)), (uneven, (448, 64, 256)),
             (low, eyes), (64-low, eyes)]

    worst = 0.
    outputs = []
    for index, (cover, geometry) in enumerate(cases):
        result = run(cover.tobytes(), geometry)
        assert result.returncode == 0, (mode, index, result.stderr[-500:])
        lines = result.stdout.splitlines()
        assert len(lines) == 4, (mode, index, len(lines))
        fields = []
        for line, ref in zip(lines, oracle(cover, *geometry)):
            assert line.startswith(b'[') and line.endswith(b']')
            actual = np.asarray(line[1:-1].split(), dtype=np.float64).reshape(ref.shape)
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(actual, ref, rtol=0, atol=ATOL,
                                       err_msg=f'{mode} case {index}')
            worst = max(worst, float(np.max(np.abs(actual-ref))))
            fields.append(actual)
            outputs.append(actual.astype('<f4').tobytes())
        m, n, _, _ = fields
        np.testing.assert_allclose(m**2+n**2, 1., rtol=0, atol=ATOL)

    raw = uneven.tobytes()
    invalid = [(raw[:-1], eyes), (raw+b'\0', eyes), (raw[:-1]+bytes([65]), eyes),
               (bytes([255])+raw[1:], eyes)]
    invalid += [(bytes([v])*4096, eyes) for v in (0, 1, 63, 64)]
    for axis, (lo, hi) in enumerate(((64,448), (64,448), (32,256))):
        for value in (lo-.125, hi+.125):
            invalid.append((raw, (*eyes[:axis], value, *eyes[axis+1:])))
    for index, (data, geometry) in enumerate(invalid):
        result = run(data, geometry)
        assert result.returncode > 0, (mode, 'invalid input', index, result.returncode)
    return outputs, dict(cases=len(cases), rejected=len(invalid), max_abs=worst)


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex', type=Path)
    exe = parser.parse_args().nex.resolve()
    reports = {}
    with tempfile.TemporaryDirectory(prefix='orilla-oracle-') as folder:
        vm, reports['run'] = exercise(exe, 'run', Path(folder))
        interp, reports['interpret'] = exercise(exe, 'interpret', Path(folder))
        assert vm == interp, 'engines differ after f32 conversion'
    print(json.dumps(reports, sort_keys=True))


if __name__ == '__main__':
    main()
