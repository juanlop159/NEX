"""Verify feedback for isolated sky, subject and ground, without model assets."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/'tools/neural'
sys.path.insert(0, str(ROOT))
from orilla_film import guide_features


def test(exe, tmp):
    rng = np.random.default_rng(877)
    rgb = rng.integers(0, 256, size=(64,64,3), dtype=np.uint8)
    seen = rng.integers(0, 256, size=rgb.shape, dtype=np.uint8)
    mask = rng.integers(0, 256, size=(64,64,1), dtype=np.uint8)
    mask[:,0] = 0
    mask[:,1] = 255
    for name, values in [('base',rgb), ('seen',seen), ('keep',mask)]:
        (tmp/(name+'.u8')).write_bytes(values.tobytes())
    base = rgb/255
    luma = base @ [.2126,.7152,.0722]
    heights = np.arange(64)*8+4
    level = np.clip(.5-1.25*(heights-184)/70,0,1)[:,None,None]
    sky = 3*level**2-2*level**3
    gray = .38+.53*sky
    env = (base*(1-gray)+luma[...,None]*gray)*([.64,.76,.92]-sky*[.38,.36,.26])
    keep = mask/255
    target = keep*base*[.79,.90,1.03]+(1-keep)*env
    basis = [[1.716056,-.087551,-3.617939,-.778560],
             [.833561,4.696007,3.393781,2.795350],
             [-.295463,-2.457851,-.059245,-3.272340]]
    want = .63*(target-seen/255) @ basis
    results = {}
    for mode in ('interpret','run'):
        cmd = [exe,mode,ROOT/'orilla_moon.nex','184','70']
        raw = subprocess.check_output(cmd, cwd=tmp, timeout=90)
        actual = np.array(raw.strip()[1:-1].split(),dtype='d').reshape(want.shape)
        results[mode] = float(np.max(np.abs(actual-want)))
        assert results[mode] < 1e-10
        bad = subprocess.run([*cmd[:-1],'31'], cwd=tmp, capture_output=True, timeout=30)
        assert bad.returncode and not bad.stdout
    # A hidden projected cell touching maximum guidance on every side
    # must come entirely from the independent prediction.
    grid = np.ones((4,4,7), dtype='f')
    flow = np.ones((4,4,3), dtype='f')
    flow[...,0] = 0
    grid[1,1,4] = flow[1,1,2] = 0
    reference = np.ones((8,8,4), dtype='f')
    result = guide_features(reference, np.zeros_like(reference), flow, grid)
    assert not result[2:4,2:4].any() and np.all(result[5:,5:] > .96)
    return dict(max_error=results, hidden_samples=4, invalid_scales=2)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    with tempfile.TemporaryDirectory(prefix='moon-') as folder:
        print(json.dumps(test(Path(sys.argv[1]).resolve(), Path(folder))))
