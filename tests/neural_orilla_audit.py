"""Audit Orilla stills. Validate the plan from observed coverage without running SD."""
import argparse
import hashlib
import json
from pathlib import Path
import copy
import re
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools/neural'))
from orilla_scene import HERE, WEIGHTS, controls, digest, fingerprint
from orilla_state import replay, signature, silhouette
from worker import parse_job
from render import Sampler
from clip_sd15_tokenizer_check import PINNED


def decode(file):
    with Image.open(file) as im:
        assert im.size == (512,512) and im.format == 'PNG' and not im.is_animated
        return np.array(im)


def verify_trace(d, n):
    trials = d['results']
    assert set(trials) in ({'scene'}, {'scene','geometry'})
    turn = d['turn']
    if turn:
        assert turn['unet'] == 92
    total = (0 if d['reused'] else 16) + (24 if len(trials)>1 else 0) + 20 + (92 if turn else 0)
    assert type(d['unet']) is int and d['unet'] == total == n
    for result in trials.values():
        assert type(d['moon']) is bool and ('moon' in result) == d['moon']
        if d['moon']:
            assert len(result['moon']) == 3
            assert all(re.fullmatch('[a-f0-9]{64}', s) for s in result['moon'])
        rows = result['trace']
        assert len(rows) == 20 and len({r['state'] for r in rows}) == 20
        for i, row in enumerate(rows, 1):
            assert row['step'] == i and row['context'] == (2 if i <= 16 else 1)
            assert 0 < row['seconds'] < float('inf')
            for name in ('raw','state'):
                assert re.fullmatch('[a-f0-9]{64}', row[name])
            assert (row['state'] != row['raw']) == (i <= 16)
            u = max(0., min(1., (17-i)/3))
            assert abs(row['projection']-u*u*(3-2*u)) < 1e-12


def verify(nex, folder, source, n, tmp):
    d = json.loads((folder/'orilla.json').read_bytes())
    assert d['version'] == 'nex-orilla/1'
    assert d['reused'] is (source is not None)
    assert d['side'] in (-1, 0, 1)
    assert d['actor']['weights'] == WEIGHTS and d['rss_bytes'] > 0
    names = ['orilla.nex','orilla_scene.py','dupla.py','dupla_light.nex','depth_take.py',
             '../casting/fit.nex','../casting/fit.py','../casting/contour.py','orilla_moon.nex','orilla_moon.py']
    assert d['sources'] == {s:digest(HERE/s) for s in names}
    assert len(d['specs']) == len(d['proof']) == 3
    first, second, location = d['specs']
    assert first['seed'] != second['seed'] and dict(location, prompt=second['prompt']) == second
    assert first['negative'] == second['negative']
    samplers = []
    for spec, proof in zip(d['specs'], d['proof']):
        task = parse_job(spec)
        assert task.width == task.height == 512 and not task.regions and task.steps == 20
        task.nex = nex
        assert proof['merges_sha256'] == PINNED['merges.txt']
        assert proof['vocab_sha256'] == PINNED['vocab.json']
        for key, tag in [('prompt','positive'), ('negative','negative')]:
            assert hashlib.sha256(spec[key].encode()).hexdigest() == proof[tag+'_prompt_sha256']
        if len(samplers) < 2:
            samplers.append(Sampler(task, tmp))
    a,b = samplers
    actor = signature(d['actor']['backend'], first, a, d['proof'][0], nex)
    assert actor == d['actor'] and d['noise'] == fingerprint(b.noise)
    prefix = replay(source or folder, actor)
    assert fingerprint(prefix) == d['prefix']
    verify_trace(d,n)
    expected = {'estimate.png','component.png','scene.png'}
    if 'geometry' in d['results']:
        expected.update(['day.png','geometry.png'])
    assert set(d['images']) == expected
    for name in expected:
        p = folder/name
        assert not p.is_symlink() and d['images'][name] == digest(p)
        shape = (512,512) if name == 'component.png' else (512,512,3)
        assert decode(p).shape == shape
    if d['turn']:
        assert d['turn']['file'] == digest(folder/'turn.json')
    fit = json.loads((folder/'fit.json').read_bytes())
    assert d['fit'] == digest(folder/'fit.json') and fit['subject'] == d['images']['estimate.png']
    assert fit['rig']['job'] == first
    left,right = fit['rig']['eyes']
    eye = [(left[0]+right[0])/2, (left[1]+right[1])/2, right[0]-left[0]]
    assert d['eye'] == eye
    for key, result in d['results'].items():
        if key == 'scene':
            image = decode(folder/'component.png')
            assert set(np.unique(image)) == {0,255}
            component = image//255
        else:
            component = np.zeros((512,512), np.uint8)
            cv2.fillPoly(component, [np.rint(silhouette(fit['rig'])).astype(np.int32)], 1)
        mask, fresh, _, _ = controls(nex,tmp,component,eye)
        assert result['field'] == fingerprint(mask)
        assert result['initial'] == fingerprint((mask*a.noise+fresh*b.noise)*float(b.grid[0]))
        assert result['cells'] == int((mask == 1).sum()) > 0
    for damage in ('clock','budget','context','release'):
        bad = copy.deepcopy(d)
        row = bad['results']['scene']['trace'][16]
        if damage == 'clock':
            row['projection'] = 1
        if damage == 'budget':
            bad['unet'] -= 1
        if damage == 'context':
            row['context'] = 2
        if damage == 'release':
            row['state'] = '0'*64
        try:
            verify_trace(bad,n)
        except AssertionError:
            continue
        raise AssertionError('unrejected mutation '+damage)
    return dict(version=d['version'], calls=n, images=len(expected), rejected=4,
                backend=actor['backend'], cells=d['results']['scene']['cells'])


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p = argparse.ArgumentParser()
    p.add_argument('nex',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('calls',type=int)
    p.add_argument('--reuse',type=Path)
    opts = p.parse_args()
    with tempfile.TemporaryDirectory() as work:
        print(json.dumps(verify(opts.nex.resolve(),opts.folder,opts.reuse,opts.calls,Path(work))))
