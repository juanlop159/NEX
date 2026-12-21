"""Check Dupla artifacts and replay initial noise without running the neural model.

Requires the trusted NEX binary used for generation. A coherent receipt does
not authenticate a process, verify hidden model states or grade a portrait.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image

from clip_sd15_check import SHA as CLIP
from clip_sd15_tokenizer_check import PINNED
from sd15_spatial_check import SHA as UNET, digest
from taesd_check import SHA as DECODER

HERE = Path(__file__).resolve().parents[1]/'tools/neural'
BASE = {'day', 'pair'}
FULL = BASE | {'free', 'start'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def hashes(row, keys):
    assert set(row) == keys
    assert all(re.fullmatch('[a-f0-9]{64}', h) for h in row.values())


def unique(fields):
    assert len(dict(fields)) == len(fields), 'duplicate JSON field'
    return dict(fields)


def check_trace(d, steps, compare):
    names = set(d['images'])
    branches = {'pair', 'start', 'plain'} & names
    fork = d['fork']
    assert type(fork) is int and 1 <= fork <= steps//2
    initial = d['initial']
    hashes(initial, names)
    assert len(set(initial.values())) == (3 if compare else 2)
    assert len({initial[k] for k in branches}) == 1
    assert len(d['trace']) == steps
    expected = steps*len(names) - fork*len(branches)
    assert type(d['unet']) is int and d['unet'] == expected
    seen = set(initial.values())
    onset = max(fork, steps*2//5) + 1
    for i, row in enumerate(d['trace'], 1):
        assert set(row) == {'step', 'seconds', 'states', 'projected', 'lit', 'raw_pair'}
        assert type(row['step']) is int and row['step'] == i
        assert type(row['seconds']) is float and 0 < row['seconds'] < math.inf
        states = row['states']
        hashes(states, names if i > fork else names - branches)
        common = 'plain' in states and i < onset
        if common:
            assert states['plain'] == states['pair']
        assert len(set(states.values())) == len(states) - int(common)
        assert seen.isdisjoint(states.values())
        seen.update(states.values())
        active = fork < i < .85*steps
        assert row['projected'] is active
        assert row['lit'] is bool(d['side'] and active and i >= onset)
        if i <= fork:
            assert row['raw_pair'] is None
        else:
            assert re.fullmatch('[a-f0-9]{64}', row['raw_pair'])
            assert (row['raw_pair'] != states['pair']) == active
            if compare and i == fork+1:
                assert row['raw_pair'] == states['start'], 'fork inputs disagree'
    assert type(d['seconds']) is float and sum(r['seconds'] for r in d['trace']) <= d['seconds'] < math.inf


def check_jobs(d, exe):
    a, b = d['jobs']
    steps = a['steps']
    assert type(steps) is int and 10 <= steps <= 32
    assert a['seed'] != b['seed'] and a['prompt'] != b['prompt'] and a['negative'] == b['negative']
    assert a['prompt'].split(', head and shoulders, ')[0] == b['prompt'].split(', head and shoulders, ')[0]
    assert len(d['tokenizer']) == len(d['independent_noise']) == 2
    for i, job in enumerate((a, b)):
        seed = job['seed']
        assert type(seed) is int and 1 <= seed <= 2147483646
        assert job == dict(seed=seed, steps=steps, width=512, height=512, guidance=6.5,
                           regions=[], prompt=job['prompt'], negative=job['negative'])
        for text in (job['prompt'], job['negative']):
            assert text.strip() and len(text) <= 256 and all(32 <= ord(c) <= 126 and c not in '<>&' for c in text)
        assert d['tokenizer'][i] == dict(tokenizer='nex-clip-ascii/1',
            merges_sha256=PINNED['merges.txt'], vocab_sha256=PINNED['vocab.json'],
            positive_prompt_sha256=sha(job['prompt'].encode()), negative_prompt_sha256=sha(job['negative'].encode()))
        # Only the schedule and initial noise cross the NEX boundary here.
        data = subprocess.check_output([exe, 'run', HERE/'sample.nex', '0', '512', '512',
            str(steps), str(seed), '6.5', '0'], env=dict(os.environ, NEX_NO_UPDATE='1'), timeout=120)
        grid, _, noise = data.splitlines()
        z = np.asarray(noise[1:-1].split(), dtype=np.float64).astype('<f4')
        assert z.size == 16384 and sha(z.tobytes()) == d['independent_noise'][i]
        key = ('day', 'free')[i]
        if key in d['initial']:
            scaled = z * float(grid[1:-1].split()[0])
            assert sha(scaled.astype('<f4').tobytes()) == d['initial'][key]
    return steps


def check(folder, exe):
    receipt = folder/'dupla.json'
    assert not receipt.is_symlink() and receipt.stat().st_size < 2**20
    d = json.loads(receipt.read_bytes(), object_pairs_hook=unique)
    assert set(d) == set('version backend side host jobs weights tokenizer light sources nex_sha256 independent_noise '
                         'initial fork trace images unet seconds rss_bytes'.split())
    assert d['version'] == 'nex-dupla/1' and d['nex_sha256'] == digest(exe)
    assert d['weights'] == {'clip-sd15': CLIP, 'sd15-unet': UNET, 'taesd_decoder': DECODER}
    assert type(d['rss_bytes']) is int and d['rss_bytes'] > 0
    assert type(d['light']) in (float, int) and 0 <= d['light'] <= 1
    assert type(d['side']) is int and d['side'] in (-1, 0, 1)
    backend, host = d['backend'], d['host']
    if backend == 'metal':
        assert host['device'] and host['mlx'] and host['mlx_peak_bytes'] > 0
    else:
        assert backend in ('cpu', 'cuda') and host['torch'] and 1 <= host['threads'] <= 4
        if backend == 'cuda':
            assert host['gpu'] and host['cuda_peak_bytes'] > 0
    sources = ['dupla.py', 'dupla.nex', 'dupla_light.nex', 'worker.py', 'render.py', 'sample.nex', 'depth_keys.py',
               'depth_take.py', 'sd15_mlx.py' if backend == 'metal' else 'sd15_torch.py']
    assert d['sources'] == {s: digest(HERE/s) for s in sources}
    names = set(d['images'])
    controls = FULL | {'plain'} if d['side'] else FULL
    assert names in (BASE, controls) and {p.stem for p in folder.glob('*.png')} == names
    pixels = set()
    for name in names:
        path = folder/(name+'.png')
        assert not path.is_symlink() and digest(path) == d['images'][name]
        with Image.open(path) as image:
            assert image.format == 'PNG' and image.mode == 'RGB' and image.size == (512, 512)
            assert not image.is_animated
            pixels.add(sha(image.tobytes()))
    assert len(pixels) == len(names)
    steps = check_jobs(d, exe)
    compare = names == controls
    check_trace(d, steps, compare)
    # Confirm each mutation fails without changing the original receipt on disk.
    bad = [('unet', d['unet']+1), ('fork', 0), ('trace', d['trace'][:-1])]
    for key, value in bad:
        changed = dict(d, **{key: value})
        reject(changed, steps, compare)
    changed = copy.deepcopy(d)
    changed['trace'][d['fork']]['projected'] = False
    reject(changed, steps, compare)
    changed = copy.deepcopy(d)
    changed['trace'][-1]['raw_pair'] = d['initial']['day']
    reject(changed, steps, compare)
    changed = copy.deepcopy(d)
    first_light = changed['trace'][max(d['fork'], steps*2//5)]
    first_light['lit'] = not first_light['lit']
    reject(changed, steps, compare)
    return dict(folder=folder.name, backend=backend, images=len(names), unet=d['unet'],
                projected=sum(r['projected'] for r in d['trace']),
                lit=sum(r['lit'] for r in d['trace']), rejected=len(bad)+3)


def reject(changed, steps, compare):
    try:
        check_trace(changed, steps, compare)
    except AssertionError:
        return
    raise AssertionError('accepted modified trace')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex', type=Path)
    p.add_argument('folders', type=Path, nargs='+')
    args = p.parse_args()
    print(json.dumps([check(folder, args.nex.resolve()) for folder in args.folders], sort_keys=True))
