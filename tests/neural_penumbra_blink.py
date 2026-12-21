"""Measure eyelid-strip brightness and temporal jumps in paired Vigía takes.

The search windows were calibrated on Eli and Luz. Valleys can be wrinkles or
shadows. Brightness changes alone cannot establish closure or natural motion.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sequence(folder):
    lit = (folder/'light.json').is_file()
    source = (folder.parent/'take' if lit else folder)/'take.json'
    take = json.loads(source.read_bytes())
    doc = json.loads((folder/'light.json').read_bytes()) if lit else take
    require(not lit or doc['take'] == sha(source), 'wrong night source')
    require(take['fps'] == 20 and take['count'] == len(doc['records']) == len(take['records']) == 80
            and not doc['preview'] and not take['preview'], 'expected four seconds at 20 fps')
    cue = take['cue']
    require(type(cue) is int and 2 <= cue <= 18 and len(take['lids']) == 2, 'invalid blink rig')
    events = [row['event'] for row in take['records']]
    require(events[cue+6][2] == 1, 'missing scheduled closure')
    paths = [folder/f'frame_{i:03}.png' for i in range(80)]
    require(set(paths) == set(folder.glob('frame_*.png')), 'expected 80 PNG files')
    frames = []
    for i, path in enumerate(paths):
        row = doc['records'][i]
        require(row['tick'] == take['records'][i]['tick'] == i and row['png'] == sha(path),
                f'wrong frame {i}')
        if cue+4 <= i <= cue+10:
            with Image.open(path) as img:
                require((img.format, img.mode, img.size) == ('PNG', 'RGB', (512, 512)), 'invalid PNG')
                frames.append(np.asarray(img.convert('L'), dtype='f'))
    settings = [take[k] for k in ('bank', 'eye', 'lids', 'cue', 'yaw')]
    return frames, take, settings + [events, lit, doc.get('side')]


def strip(frames, eye):
    x, y, r, h, roll = eye
    require(4 <= r <= 80 and 3 <= h <= 32, 'unsupported eyelid size')
    half = int(.75*r)
    v, u = np.mgrid[-int(2.25*h)-2:int(3.25*h)+3, -half-1:half+2]
    c, s = np.cos(roll), np.sin(roll)
    grid = np.stack([x-.5+c*u-s*v, y-.5+s*u+c*v], axis=2).astype('f')
    require(grid.min() >= 0 and grid.max() <= 511, 'eye outside frame')
    return np.stack([cv2.remap(f, grid, None, cv2.INTER_LINEAR) for f in frames]), v[:, 0]


def ridges(patch, y, h):
    p = np.median(np.lib.stride_tricks.sliding_window_view(patch, 3, axis=1), axis=-1)
    radius = round(.65*h)
    lines = np.lib.stride_tricks.sliding_window_view(p, 2*radius+1, axis=0)
    center = lines[..., radius]
    depth = np.minimum(lines[..., :radius].max(-1), lines[..., radius+1:].max(-1)) - center
    minima = (center < lines[..., radius-1]) & (center <= lines[..., radius+1])
    score = np.where(minima, np.maximum(depth, 0), 0)
    v = y[radius:-radius, None]
    lower = np.where((v >= 0) & (v <= 2.6*h), score, 0)
    primary = lower.max(0)
    pos = v[lower.argmax(0), 0]
    second = np.where(abs(v-pos) >= .55*h, lower, 0).max(0)
    valid = primary >= 12
    near = np.where(v <= 1.25*h, lower, 0)
    fold = np.where((v >= -1.5*h) & (v < 0), score, 0)
    return dict(lower=float(np.median(primary)), near=float(np.median(near.max(0))),
                fold=float(np.median(fold.max(0))), coverage=float(valid.mean()),
                lower_y_px=float(np.median(pos[valid])) if valid.any() else None,
                double_fraction=float((second >= np.maximum(12, primary*.5)).mean()))


def temporal(series):
    pair = np.abs(np.diff(series, axis=0)).mean(axis=(1, 2))
    accel = np.abs(np.diff(series, n=2, axis=0)).mean(axis=(1, 2))
    return dict(pair_mae=pair.tolist(), peak_second=float(accel.max()))


def compare(control, candidate, eyes):
    result = []
    for eye in eyes:
        h = eye[3]
        a, y = strip(control, eye)
        b, _ = strip(candidate, eye)
        band = (y >= -1.5*h) & (y <= 2.6*h)
        def report(series):
            return dict(frames=[ridges(f, y, h) for f in series], **temporal(series[:, band]))
        result.append(dict(control=report(a), candidate=report(b),
                           intervention=temporal((b-a)[:, band])))
    return result


def self_test():
    y = np.arange(-16, 24)
    def valley(pos):
        return np.tile(np.maximum(0, 1-abs(y[:, None]-pos)/2), (1, 31))
    def measure(signal):
        return ridges(140-60*signal, y, 6)
    clean = measure(valley(4)+valley(-5))
    require(clean['lower'] == clean['fold'] == clean['near'] == 60 and
            clean['coverage'] == 1 and clean['double_fraction'] == 0, 'single')
    require(measure(valley(4)+valley(10))['double_fraction'] == 1, 'double')
    require(measure(.1*valley(4))['coverage'] == 0, 'faint')
    far = measure(valley(13))
    require(far['lower_y_px'] == 13 and far['near'] == 0, 'displaced')
    require(measure(0*valley(4))['lower_y_px'] is None, 'blank')
    frames = np.ones((7, 16, 32))*90
    require(temporal(frames)['peak_second'] == 0, 'steady')
    frames[2] += 40
    require(temporal(frames)['peak_second'] == 80, 'flash')
    return dict(self_test=['single', 'double', 'faint', 'displaced', 'blank', 'steady', 'flash'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('clips', nargs='*', type=Path)
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.self_test and not args.clips:
        return self_test()
    if args.self_test or len(args.clips) != 2:
        p.error('supply CONTROL CANDIDATE or --self-test')
    try:
        a, take, config = sequence(args.clips[0])
        b, _, other = sequence(args.clips[1])
        require(config == other, 'use the same bank, tracks and pass')
        cue = take['cue']
        return dict(ticks=list(range(cue+4, cue+11)), closure=cue+6, order='screen left to right',
                    units='luma 0..255, offsets in pixels, fractions 0..1', eyes=compare(a, b, take['lids']))
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    print(json.dumps(main(), allow_nan=False))
