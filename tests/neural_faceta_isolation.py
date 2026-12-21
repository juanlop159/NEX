"""Check what Faceta must leave alone, including the two nominal eye apertures.

These are fixed windows from the fitted rig. A pass measures isolation of the
new path in the tested clips. It cannot prove anatomy, gaze, or identity.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image


def load(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def windows(bank):
    meta = load(bank/'bank.json')
    assert sha(bank/'fit.json') == meta['files']['fit.json']
    eyes = load(bank/'fit.json')['rig']['eyes']
    assert len(eyes) == 2
    boxes = []
    for x, y, rx, ry, _ in eyes:
        left, top, right, bottom = map(round, (x-rx, y-ry, x+rx, y+ry))
        assert 0 <= left < right <= 512 and 0 <= top < bottom <= 512
        boxes.append((left, top, right, bottom))
    return boxes


def check(src, dst, boxes, raw):
    if raw:
        old, new = (load(p/'take.json') for p in (src, dst))
        assert new['detail'] and not old.get('detail')
        for k in ('bank', 'nex', 'yaw', 'cue', 'control', 'eye', 'lids'):
            assert new[k] == old[k], k
        assert len(old['records']) == len(new['records']) == 80
        for a, b in zip(old['records'], new['records']):
            assert all(a[k] == b[k] for k in a if k != 'png'), a['tick']
    assert sha(src/'mix.wav') == sha(dst/'mix.wav')
    altered, pixels = [], 0
    for i in range(80):
        name = f'frame_{i:03}.png'
        with Image.open(src/name) as a, Image.open(dst/name) as b:
            assert a.size == b.size == (512, 512) and a.mode == b.mode == 'RGB'
            diff = np.any(np.asarray(a) != np.asarray(b), axis=2)
            for x, y, u, v in boxes:
                assert not diff[y:v, x:u].any(), (name, x, y)
                pixels += (v-y)*(u-x)
            if diff.any():
                altered.append(i)
    assert altered
    return dict(identical_eye_pixels=pixels, changed_frames=len(altered),
                identical_wav=sha(src/'mix.wav'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control', type=Path)
    parser.add_argument('session', type=Path)
    parser.add_argument('--bank', type=Path)
    parser.add_argument('--control-night', type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error('enable assertions')
    bank = args.bank or args.session/'take'
    assert sha(bank/'bank.json') == load(args.control/'take.json')['bank']
    boxes = windows(bank)
    result = dict(windows=boxes, take=check(args.control, args.session/'take', boxes, True))
    if args.control_night:
        result['night'] = check(args.control_night, args.session/'night', boxes, False)
    print(json.dumps(result))
