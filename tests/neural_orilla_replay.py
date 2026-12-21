"""Exercise Orilla's exact call budgets and synthetic prefix replay without weights."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools/neural'))
from orilla_state import replay, signature


def budgets(nex, tmp):
    def run(*args, error=None):
        # Even an incorrectly accepted budget cannot reach licensed assets.
        p = subprocess.run([sys.executable, '-B', ROOT/'orilla', 'Eli', 'muelle',
                            '--nex', nex, '--weights', tmp/'absent', *args],
                           cwd=tmp, capture_output=True, text=True, timeout=45)
        if error is None:
            p.check_returncode()
            return json.loads(p.stdout)
        assert p.returncode == 2 and not p.stdout and error in p.stderr, (args, p.stderr)

    # 16 shared portrait steps plus 20 location steps. Comparison adds
    # four daylight steps and another 20 for the geometric control.
    cases = [((), 36), (('-r', 'prior'), 20), (('--compare',), 60),
             (('--compare', '-r', 'prior'), 44),
             (('--giro', '-3'), 128), (('--giro', '12', '-r', 'prior'), 112),
             (('--giro', '14', '--compare'), 152),
             (('--giro', '-14', '--compare', '-r', 'prior'), 136)]
    job = None
    for (args, calls), engine in zip(cases, ('-m', '-c', '-g', '-c')*2, strict=True):
        plan = run(*args)
        assert plan['unet'] == calls and plan['reuse'] is ('-r' in args)
        assert [spec['seed'] for spec in plan['specs']] == [2654, 8143, 8143]
        assert plan['side'] == -1 and 'harbor' in plan['specs'][2]['prompt']
        assert plan['giro'] == (int(args[1]) if '--giro' in args else None)
        if job is None:
            job = plan['specs'][0]
        assert plan['specs'][0] == job
        for offset in (-1, 1):
            run(*args, engine+str(calls+offset), '-o', 'shot', error=f'exactly {calls} calls')
        run(*args, engine+str(calls), '-o', 'shot', error='expected weights')
    explicit = run('--giro', '6', '--cuello', '--luna', '-r', 'prior')
    assert explicit == run('-n6', '-r', 'prior') and explicit['unet'] == 112
    assert run('-n-6')['giro'] == -6
    run('--cuello', error='requires --giro')
    run('--giro', '6', '-n6', error='not allowed with argument')
    run('-n0', error='absolute turn')
    for yaw in ('0', '-15', '15'):
        run('--giro', yaw, error='absolute turn')
    run('-o', 'shot', error='exactly 36 calls')
    run('-m36', error='exactly 36 calls')
    run('-c36', '-m36', '-o', 'shot', error='not allowed with argument')
    run('--scene-seed', '2654', error='distinct seeds')
    assert not list(tmp.iterdir()), 'unexpected output from planning or rejection'
    return job, dict(plans=len(cases), budget_rejects=2*len(cases)+3,
                     missing_weights=len(cases), seed_rejects=1, turn_rejects=6, alias=True)


def codecs():
    import runpy
    from unittest.mock import patch

    check = runpy.run_path(str(ROOT/'orilla'))['check_codecs']
    with patch('shutil.which', return_value='ffmpeg'):
        for encoders in [' V..... libx264rgb\n A..... aac', ' V..... libx264\n A..... aac_at']:
            with patch('subprocess.check_output', return_value=encoders):
                try:
                    check()
                except ValueError as exc:
                    assert 'libx264' in str(exc)
                else:
                    raise AssertionError('accepted missing codec')
        with patch('subprocess.check_output', return_value=' V..... libx264\n A..... aac'):
            check()
    return 2


def prefixes(nex, job, tmp):
    shape = (16, 2, 64, 64, 4)
    data = np.arange(np.prod(shape), dtype='<f4').reshape(shape)
    raw = data.tobytes()
    sampler = SimpleNamespace(noise=np.zeros((1, 64, 64, 4), dtype='<f4'))
    expected = signature('cpu', job, sampler, {'fixture': True}, nex)
    assert expected['job'] == job and expected['backend'] == 'cpu'
    assert expected['nex'] == hashlib.sha256(nex.read_bytes()).hexdigest()
    record = dict(signature=expected, seconds=[0.01]*16, sha256=hashlib.sha256(raw).hexdigest())
    root = tmp/'state'
    root.mkdir()
    manifest, binary = root/'prefix.json', root/'prefix.f32'
    manifest.write_text(json.dumps(record))
    binary.write_bytes(raw)
    decoded = replay(root, expected)
    assert decoded.shape == shape and decoded.dtype == np.dtype('<f4')
    assert decoded.tobytes() == raw

    rejected = []
    def reject(case, message, source=root, want=expected):
        try:
            replay(source, want)
        except ValueError as exc:
            assert message in str(exc), (case, exc)
            rejected.append(case)
        else:
            raise AssertionError(f'accepted {case}')

    for key, value in [('seed', 2655), ('prompt', 'another subject'),
                       ('nex', 'f'*64), ('backend', 'metal')]:
        other = copy.deepcopy(expected)
        target = other['job'] if key in ('seed', 'prompt') else other
        assert target[key] != value
        target[key] = value
        reject(key, 'incompatible', want=other)
    binary.write_bytes(raw[:-1])
    reject('truncated', 'size')
    binary.write_bytes(raw[:-1]+bytes([raw[-1] ^ 1]))
    reject('changed-byte', 'changed prefix')
    bad = data.copy()
    for value, label in [(np.inf, 'infinity'), (np.nan, 'nan')]:
        bad[-1, 1, 63, 63, 3] = value
        changed = bad.tobytes()
        binary.write_bytes(changed)
        manifest.write_text(json.dumps(dict(record, sha256=hashlib.sha256(changed).hexdigest())))
        reject(label, 'non-finite')

    # Link targets are valid, so corruption cannot explain a rejection.
    binary.write_bytes(raw)
    manifest.write_text(json.dumps(record))
    link = tmp/'alias'
    link.symlink_to(root, target_is_directory=True)
    reject('directory-link', 'linked source', link)
    for item, regular in [(binary, manifest), (manifest, binary)]:
        linked = tmp/item.suffix[1:]
        linked.mkdir()
        (linked/item.name).symlink_to(item)
        (linked/regular.name).write_bytes(regular.read_bytes())
        reject(item.name+'-link', 'link', linked)
    return dict(bytes=len(raw), exact=True, rejected=rejected)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex', type=Path)
    exe = parser.parse_args().nex.resolve()
    os.environ['NEX_NO_UPDATE'] = '1'
    with tempfile.TemporaryDirectory(prefix='orilla-replay-') as td:
        subject, cli = budgets(exe, Path(td))
        print(json.dumps(dict(cli=cli, codec_rejects=codecs(), replay=prefixes(exe, subject, Path(td))), sort_keys=True))
