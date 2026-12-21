"""Matched-pose eye diagnostics. Similarity to the first frame is not an identity score."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def data(folder, filename):
    return json.loads((folder/filename).read_bytes())


def check(a, b):
    jobs = [data(d, 'orilla.json') for d in (a, b)]
    turns = [data(d, 'turn.json') for d in (a, b)]
    for key in ('specs', 'prefix', 'noise', 'eye', 'side', 'actor', 'images'):
        assert jobs[0][key] == jobs[1][key], key
    for key in ('head', 'signature', 'wav', 'fps', 'rate', 'samples'):
        assert turns[0][key] == turns[1][key], key
    for folder, job, clip in zip((a, b), jobs, turns):
        def verify(name, expected):
            assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == expected, name
        verify('turn.json', job['turn']['file'])
        verify('mix.wav', clip['wav'])
        verify('fit.json', job['fit'])
        verify('scene.png', job['images']['scene.png'])
        assert clip['records'][0]['png'] == job['images']['scene.png']
        assert len(clip['records']) == 24
        for i, row in enumerate(clip['records']):
            verify(f'pose_{i:02}.png', row['png'])
            assert row['tick'] == i and len(row['refinements']) == (4 if i else 0)
    for x, y in zip(turns[0]['records'], turns[1]['records']):
        for k in ('projection', 'refinements', 'sample'):
            assert x[k] == y[k], (x['tick'], k)
    first, second = [job['results']['scene']['trace'] for job in jobs]
    assert len(first) == len(second) == 20
    for x, y in zip(first, second):
        for k in ('raw', 'state', 'step', 'context'):
            assert x[k] == y[k], k
    return sorted(data(a, 'fit.json')['style']['eyes'])


def track(frame, template, x, y):
    # Permit 32 pixels horizontally and 4 vertically. Never move the reference.
    area = frame[y-11:y+11, x-45:x+45]
    response = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(response)
    dx, dy = u-32, v-4
    residual = frame - cv2.GaussianBlur(frame, (0, 0), 1.5)
    x, y = x+dx, y+dy
    detail = np.std(residual[y-5:y+5, x-10:x+10])
    return [dx, dy, round(score, 5), round(float(detail), 5)]


def stats(folder, eyes):
    frames = [cv2.imread(str(folder/f'pose_{i:02}.png'), 0).astype(np.float32) for i in range(24)]
    base = frames[0]
    output = {}
    for label, (u, v, _) in zip(('screen_left', 'screen_right'), eyes, strict=True):
        x, y = round(u), round(v)
        assert 45 <= x <= 467 and 11 <= y <= 501
        template = base[y-7:y+7, x-13:x+13]
        assert template.std() > 1
        rows = [track(f, template, x, y) for f in frames]
        scores, energy = np.array(rows).T[2:, 1:]
        output[label] = dict(origin=[x, y], min_zncc=float(min(scores)),
                             median_zncc=round(float(np.median(scores)), 5),
                             median_detail=round(float(np.median(energy)), 5),
                             details=rows)
    delta = [np.mean(abs(f[:100,:100]-base[:100,:100])) for f in frames[1:]]
    output['corner_max_mae'] = round(float(max(delta)), 6)
    return output


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('before', type=Path)
    p.add_argument('after', type=Path)
    args = p.parse_args()
    assert args.before.resolve() != args.after.resolve()
    points = check(args.before, args.after)
    print(json.dumps(dict(equal=dict(steps=20, projections=24, refinements=92, wav=True),
                          fields=['dx', 'dy', 'zncc', 'high_pass_std'],
                          before=stats(args.before, points), after=stats(args.after, points))))
