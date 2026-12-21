"""Plan and exposure contract. No weights, network, Swift or GPU required."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def field(exe, mode, side):
    proc = subprocess.run([exe, mode, ROOT/'tools/neural/dupla_light.nex', str(side)],
                          capture_output=True, timeout=60, check=False)
    if abs(side) != 1:
        assert proc.returncode > 0
        return
    proc.check_returncode()
    return np.asarray(proc.stdout.strip()[1:-1].split(), dtype=float).reshape(64, 64, 4)


def main():
    assert __debug__
    os.environ['NEX_NO_UPDATE'] = '1'
    exe = Path(sys.argv[1]).resolve()
    # Independent RGB-basis calculation with the measured, unrounded Jacobian.
    response = np.asarray([[.21950393,.17565466,.17072916],[.14270642,.19846092,.08221214],
                           [-.14898860,.11445023,.16198869],[-.12430844,-.16699587,-.38568923]])
    y, x = np.mgrid[:64, :64]
    falloff = np.exp(-3.4*((x-31.5)/32-.43)**2-1.8*((y-23.5)/32)**2)
    desired = falloff[..., None]*[.42,.34,.19] - [.46,.43,.35]
    expected = desired @ np.linalg.pinv(response)
    worst = 0.
    for mode in ('run', 'interpret'):
        right, left = (field(exe, mode, s) for s in (1, -1))
        np.testing.assert_array_equal(right[:, ::-1], left)
        np.testing.assert_allclose(right, expected, atol=1e-6, rtol=0)
        worst = max(worst, float(np.max(np.abs(right-expected))))
        for side in (0, .5, 2):
            field(exe, mode, side)

    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        def cli(*args, fail=False):
            q = subprocess.run([sys.executable, '-B', ROOT/'dupla', '--nex', exe, *args],
                               cwd=tmp, capture_output=True, timeout=30)
            if fail:
                assert q.returncode == 2 and not q.stdout and b'Traceback' not in q.stderr, q
                return
            q.check_returncode()
            return json.loads(q.stdout)
        a = cli('Eli', 'muelle')
        assert a['side'] == -1 and a['unet'] == 34 and a['fork'] == 6
        assert [j['seed'] for j in a['jobs']] == [2654, 8143]
        assert 'dark harbor' in a['jobs'][1]['prompt']
        assert cli('Inés', 'faroles', '--compare')['unet'] == 82
        assert cli('Luz', 'anden', '--side', '0', '--compare')['unet'] == 68
        manual = cli('adult woman with grey hair', 'lit by a lamp', '--seeds', '4', '9')
        assert manual['side'] == 0 and manual['jobs'][1]['seed'] == 9
        bad = [('Eli', 'anden', '-o', 'out'), ('Eli','muelle','-m34'),
               ('Eli','muelle','-c34','-o','out','--compare'),
               ('Luz', 'faroles', '--seeds', '1', '1'), ('Nai', ' '),
               ('Eli', '<tag>'), ('Eli', 'x'*241), ('Eli', 'muelle', '--side', '2'),
               ('Eli','anden','-g34','-o','.', '--weights','.'),
               ('Eli','anden','-g34','-o','out','--weights','.'), ('Eli', 'noche🌙')]
        for args in bad:
            cli(*args, fail=True)
        assert not list(tmp.iterdir())
    print(json.dumps(dict(modes=2, max_field_error=worst, field_rejects=6,
                          plans=4, cli_rejects=len(bad))))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    main()
