"""Model-free NEX checks: python3 -B tests/neural_vigia_fields.py bin/nex-darwin-arm64"""
import argparse
import math
import os
from pathlib import Path
import subprocess

import numpy as np


HERE = Path(__file__).resolve().parents[1] / 'tools/neural'


def run(nex, program, *args, reject=False):
    result = subprocess.run([nex, 'run', HERE / f'vigia_{program}.nex', *map(str, args)],
                            capture_output=True, text=True, timeout=60,
                            env=dict(os.environ, NEX_NO_UPDATE='1'))
    if reject:
        assert result.returncode > 0 and 'assertion failed' in result.stderr, (program, args, result)
        return
    result.check_returncode()
    rows = result.stdout.splitlines()
    assert all(row.startswith('[') and row.endswith(']') for row in rows)
    values = np.array([row[1:-1].split() for row in rows], dtype=float)
    assert values.shape == ((1, 400) if program == 'clock' else (128, 384))
    assert np.isfinite(values).all()
    return values.reshape((80, 5) if program == 'clock' else (128, 128, 3))


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)


def clock(nex):
    for yaw, cue in ((1, 2), (6, 6), (12, 18)):
        right = run(nex, 'clock', yaw, cue, 0)
        left = run(nex, 'clock', -yaw, cue, 0)
        angle, gaze, blink, brow, breath = right.T
        close(angle, -left[:, 0])
        close(right[:, 2:], left[:, 2:])
        close(breath, np.sin(np.arange(80) * (2*math.pi/79)))
        close(gaze + left[:, 1], .46*breath)
        focus = (gaze - .23*breath + angle) / yaw
        t = np.arange(80) - cue
        close(focus[t <= 1], 0)
        assert focus[cue+2] > 0 and focus[cue+3] > 1
        close(focus[(8 <= t) & (t <= 43)], 1)
        close(focus[t >= 47], 0)
        assert np.all((angle >= 0) & (angle <= yaw))
        close(angle[(t <= 4) | (t >= 60)], 0)
        assert np.all(np.diff(angle[cue+4:cue+18]) > 0)
        close(angle[cue+24], .965*yaw)
        close(angle[cue+35:cue+46], yaw)
        assert np.all(np.diff(angle[cue+45:cue+61]) < 0)
        assert np.all((blink >= 0) & (blink <= 1))
        np.testing.assert_array_equal(np.flatnonzero(blink == 1), [cue+6])
        np.testing.assert_array_equal(np.flatnonzero(blink), cue + np.arange(5, 11))
        assert np.all(np.diff(blink[cue+6:cue+12]) < 0)
        close(brow[cue+8:cue+11], .3)
        close(brow[(t <= 3) | (t >= 24)], 0)
    for bad in (0, 13, -13, 1.5):
        run(nex, 'clock', bad, 6, 0, reject=True)
    for bad in (1, 19, 5.5):
        run(nex, 'clock', 6, bad, 0, reject=True)
    run(nex, 'clock', 6, 6, 2, reject=True)


def jaw(nex):
    face = (258, 194, 64, 258, 258, 32)
    roll = math.atan2(5, 12)
    straight, plus, minus = [run(nex, 'jaw', *face, r) for r in (0, roll, -roll)]
    for field in (straight, plus, minus):
        w, depth, lateral = field.transpose(2, 0, 1)
        assert w.max() == 1 and w.min() == 0
        assert not field[w == 0].any()
        assert np.all((depth >= .53*64*w) & (depth <= .86*64*w))
        assert not field[[0, -1]].any() and not field[:, [0, -1]].any()
    close(plus[:, 1:], minus[:, :0:-1] * [1, 1, -1])
    assert not straight[:66].any() and not straight[88:].any()
    # A 5-12-13 triangle rotates points exactly onto other grid centers.
    for offset in (-13, 0, 13):
        center = straight[77, 64+offset]
        if offset:
            assert 0 < center[0] < 1
        else:
            assert center[0] == 1
        close(center[2], 4*offset*center[0])
        close(plus[76+5*offset//13, 59+12*offset//13], center)
    fraction = (24/64 - .09) / .52
    weight = fraction**2 * (3 - 2*fraction)
    close(straight[70, 64], [weight, weight*64*.86, 0])
    # Translate a wide support into both lower corners, including the last cell.
    for cx, mx, col in ((64, 2, 0), (448, 510, -1)):
        edge = run(nex, 'jaw', cx, 278, 128, mx, 406, 64, 0)
        close(edge[-1, col], 2*straight[77, 64] * [.5, 1, 1])
        assert not edge[0].any()
    for bad in ((63, *face[1:], 0), (258, 194, 31, 258, 230, 16, 0),
                (258, 194, 64, 294, 258, 32, 0), (258, 194, 64, 258, 194, 32, 0),
                (*face[:5], 52, 0), (*face, .551), (*face, -.551)):
        run(nex, 'jaw', *bad, reject=True)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex', type=Path)
    exe = parser.parse_args().nex.resolve()
    clock(exe)
    jaw(exe)
    print('Vigia clock and jaw fields passed')
