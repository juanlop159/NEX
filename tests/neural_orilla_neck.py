"""Measure Orilla inverse fields with actual NEX rings, without weights or RGB."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools/neural'))
from head_turn import displacement, project, resample
from orilla_neck import extend


def fields(config, eye, angles):
    origin = None
    for yaw in angles:
        head = dict(start=[*eye, 0], finish=[*eye, yaw])
        if origin is None:
            origin, _ = project(config, Path.cwd(), head, 0)
        grid, _ = project(config, Path.cwd(), head, 1)
        base = displacement(origin, grid, head)
        base.flags.writeable = grid.flags.writeable = False
        out = extend(base, grid, eye, yaw)
        assert out.shape == (128,128,3) and out.dtype == np.float32
        assert np.isfinite(out).all() and not np.shares_memory(out, base)
        dx, support, visible = out.transpose(2,0,1)
        assert np.all((0 <= visible) & (visible <= support) & (support <= 1))
        hidden = (grid[...,6] > 0) & (grid[...,4] == 0)
        if abs(yaw) == 14:
            assert hidden.any(), 'occlusion control must contain hidden patches'
        assert not visible[hidden].any()
        assert not dx[support == 0].any() and not out[:16,:16].any()
        assert np.all(dx*yaw <= 0), 'expected an inverse map'
        for axis in (0, 1):
            assert np.abs(np.diff(dx, axis=axis)).max() <= 1.40001
        if yaw == 0:
            assert not dx.any()
            for stride in (2, 8):
                n = 512//stride
                field = np.arange(n*n, dtype='f').reshape(n,n,1)
                assert np.array_equal(field, resample(field, out, stride)[0])
        yield base, out


def run(config):
    eye = (279.75, 173.75, 77.5)
    angles = (0, .01, 3, 6, -6, 14, -14)
    maps = dict(zip(angles, fields(config, eye, angles), strict=True))
    assert 0 < abs(maps[.01][1][...,0]).max() < .025
    points = dict(nose=(290,217), left=(240,175), right=(320,175),
                  beard=(280,315), hair=(273,38), ear=(393,175))
    for yaw in (6, -6):
        base, out = maps[yaw]
        before, after = [
            {key: abs(float(field[y//4,x//4,0])) for key, (x,y) in points.items()}
            for field in (base, out)]
        assert 8 <= after['nose'] <= 11 and 1 <= after['ear'] <= 3
        for name in ('hair', 'beard', 'ear'):
            assert before[name] == 0 and after[name] > 1
            x, y = points[name]
            assert out[y//4,x//4,2] > 0
        far = 'left' if yaw > 0 else 'right'
        assert after[far] > 2*before[far] and min(after['left'], after['right']) > 6
        assert abs(after['left'] - after['right']) < 1
        print(json.dumps(dict(yaw=yaw, before_px=before, after_px=after)))
    assert 1.9 < maps[6][1][54,72,0]/maps[3][1][54,72,0] < 2.1

    # Align the pivot to the 4 px lattice, then translate and double scale.
    samples = []
    for cx, cy, d in ((194,162,32), (258,258,64)):
        (_, plus), (_, minus) = fields(config, (cx,cy,d), (6,-6))
        row, col = cy//4, cx//4
        radius = d//2
        span = slice(col-radius, col+radius+1)
        np.testing.assert_allclose(plus[:,span,0], -minus[:,span,0][:,::-1], atol=1e-5)
        samples.append([plus[row+v*d//4, col+u*d//4, 0]/d
                        for u,v in ((0,0), (-1,0), (1,0), (0,-2), (0,2))])
    np.testing.assert_allclose(*samples, atol=1e-5)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex', type=Path)
    os.environ['NEX_NO_UPDATE'] = '1'
    run(SimpleNamespace(nex=parser.parse_args().nex.resolve(), width=512, height=512))
