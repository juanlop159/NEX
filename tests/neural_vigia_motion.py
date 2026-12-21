"""Read-only, pixel-only comparison of two 80-frame Vigia shots of Eli at the dock.

Run with python3 -B tests/neural_vigia_motion.py CONTROL CANDIDATE [--symmetric].
Uses the screen coordinates from Jurado-luna.md (Orilla, 2026-12-20).
These are texture tracks, not anatomical landmarks or biometric identity.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


# Decoded RGB SHA-256 of the independent Orilla reference (cielo/pose_00.png).
ELI = 'a70d33b57f53bce9f3f2ae078a6874c1f244073c51d3f942847813006e3ff994'
COUNT = 80
POINTS = dict(left_eye=(246, 179), right_eye=(330, 170), nose=(301, 229),
              mouth=(284, 264), ear=(399, 173), chin=(291, 336), hair=(280, 84))
COLOR = [(450, 122), (411, 191), (427, 191), (399, 35), (92, 319)]
# Static regions away from the head and clothing. Coordinates are half-open.
BACKGROUND = [(0, 0, 140, 340), (440, 96, 512, 230), (0, 400, 94, 512)]
SAMPLES = [0, 8, 12, 16, 23, 32, 40, 48, 56, 64, 72, 79]
BLINK = range(8, 17)
JURY = (-6, 26)
SYMMETRIC = (-26, 26)


def patch(gray, x, y):
    return gray[y-7:y+8, x-9:x+10]


def zncc(template, windows):
    a = template - template.mean()
    b = windows - windows.mean(axis=(-2, -1), keepdims=True)
    denom = np.sqrt((a*a).sum() * np.einsum('...ij,...ij->...', b, b))
    with np.errstate(invalid='ignore', divide='ignore'):
        scores = np.einsum('ij,...ij->...', a, b) / denom
    return scores.clip(-1, 1)


@dataclass(frozen=True)
class Match:
    dx: int | None
    dy: int | None
    score: float | None
    margin: float | None
    flags: tuple


def locate(reference, current, x, y, bounds):
    lo, hi = bounds
    area = current[y-10:y+11, x+lo-9:x+hi+10]
    windows = np.lib.stride_tricks.sliding_window_view(area, (15, 19))
    scores = zncc(patch(reference, x, y), windows)
    if not np.isfinite(scores).any():
        return Match(None, None, None, None, ('flat',))
    # Columns first, then rows. Last rounded maximum wins (greatest X, then Y).
    rounded = scores.round(3)
    xs, ys = np.where(rounded.T == np.nanmax(rounded))
    i, j = int(ys[-1]), int(xs[-1])
    dx, dy = j + lo, i - 3
    flags = []
    if len(xs) > 1:
        flags.append('tie')
    if dx in bounds or abs(dy) == 3:
        flags.append('boundary')
    score = float(scores[i, j])
    scores[max(0, i-1):i+2, max(0, j-1):j+2] = np.nan
    margin = score - float(np.nanmax(scores)) if np.isfinite(scores).any() else None
    return Match(dx, dy, score, margin, tuple(flags))


def track(reference, current, x, y, bounds):
    m = locate(reference, current, x, y, bounds)
    if m.dx is None:
        return m
    reverse = locate(current, reference, x+m.dx, y+m.dy, (-bounds[1], -bounds[0]))
    if reverse.flags or (reverse.dx, reverse.dy) != (-m.dx, -m.dy):
        return Match(m.dx, m.dy, m.score, m.margin, m.flags + ('reverse',))
    return m


def stats(values):
    items = [(i, v) for i, v in enumerate(values) if v is not None]
    if not items:
        return dict(n=0)
    indices, series = zip(*items)
    return dict(n=len(items), min=min(series), min_frame=indices[np.argmin(series)],
                mean=float(np.mean(series)), median=float(np.median(series)), max=max(series),
                max_frame=indices[np.argmax(series)])


def kinematics(matches):
    # Keep the integer grid. Never join disjoint stretches over a lost match.
    xy = np.array([(m.dx, m.dy) for m in matches], dtype=float)
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    acc = np.linalg.norm(np.diff(xy, n=2, axis=0), axis=1)
    clean = np.array([not m.flags for m in matches])
    usable = clean[:-2] & clean[1:-1] & clean[2:]
    observed = np.isfinite(acc)

    def rms(mask):
        return float(np.sqrt(np.mean(acc[mask]**2))) if mask.any() else None

    return dict(max_step_px=float(np.nanmax(step)) if np.isfinite(step).any() else None,
                triples=int(observed.sum()), rms_second_diff_px=rms(observed),
                unflagged_triples=int(usable.sum()), unflagged_rms_second_diff_px=rms(usable))


def summarize(matches):
    flags = {reason: [i for i, m in enumerate(matches) if reason in m.flags]
             for reason in ('flat', 'tie', 'boundary', 'reverse')}
    return dict(dx=stats(m.dx for m in matches), dy=stats(m.dy for m in matches),
                zncc=stats(m.score for m in matches), margin=stats(m.margin for m in matches),
                flagged_frames={k: v for k, v in flags.items() if v},
                unflagged=sum(not m.flags for m in matches), motion=kinematics(matches),
                samples=[[matches[i].dx, matches[i].dy, matches[i].score] for i in SAMPLES])


def separation(left, right):
    # Horizontal distance change from the initial 84 px between the two patches.
    change = [b.dx - a.dx if a.dx is not None and b.dx is not None else None
              for a, b in zip(left, right, strict=True)]
    clean = [d if not a.flags and not b.flags else None for d, a, b in zip(change, left, right)]
    return dict(delta_px=stats(change), unflagged_delta_px=stats(clean),
                samples_px=[change[i] for i in SAMPLES if i < len(change)])


def gradient_rms(a):
    f = a.astype(float)
    return float(np.sqrt(((np.diff(f, axis=0)**2).mean() + (np.diff(f, axis=1)**2).mean()) / 2))


def blink(reference, frames, center, matches):
    # During closure a fresh search might lock onto a nearby open-eye texture.
    # Fix each eye path by interpolating the two flanking matches instead.
    x, y = center
    template = patch(reference, x, y)
    baseline = gradient_rms(template)
    a, b = matches[BLINK[0]], matches[BLINK[-1]]
    if a.dx is None or b.dx is None or baseline == 0:
        return dict(unavailable='flat reference or flank')
    correlations, detail = [], []
    for i in BLINK:
        t = (i-BLINK[0]) / (BLINK[-1]-BLINK[0])
        sample = patch(frames[i], x+round(a.dx+t*(b.dx-a.dx)), y+round(a.dy+t*(b.dy-a.dy)))
        z = float(zncc(template, sample))
        correlations.append(z if np.isfinite(z) else None)
        detail.append(gradient_rms(sample) / baseline)
    return dict(flank_flags=[a.flags, b.flags], zncc=correlations, gradient_ratio=detail,
                gradient_change_8_to_12=detail[4]-detail[0],
                gradient_change_12_to_16=detail[-1]-detail[4])


def background_error(a, b):
    diffs = [np.abs(a[y:v, x:u].astype(np.int16) - b[y:v, x:u])
             for x, y, u, v in BACKGROUND]
    return float(sum(d.sum() for d in diffs) / sum(d.size for d in diffs))


def sequence(directory):
    names = [f'frame_{i:03d}.png' for i in range(COUNT)]
    found = {p.name for p in directory.glob('frame_*.png')}
    if found != set(names):
        raise ValueError(f'{directory}: expected frame_000.png through frame_079.png, '
                         f'first mismatch {min(found ^ set(names))}')
    for name in names:
        path = directory / name
        with Image.open(path) as im:
            if im.format != 'PNG' or im.size != (512, 512) or im.mode != 'RGB' or im.is_animated:
                raise ValueError(f'{path}: expected a 512x512 RGB PNG still')
            yield np.array(im)


def excursion(tracks):
    # Compare jaw and hair at the same instant as the first largest nose excursion.
    nose = tracks['nose']
    observed = [i for i, m in enumerate(nose) if m.dx is not None]
    if not observed:
        return None
    i = max(observed, key=lambda j: abs(nose[j].dx))
    return dict(frame=i, dx={k: ms[i].dx for k, ms in tracks.items()},
                flagged=[k for k, ms in tracks.items() if ms[i].flags])


def analyze(reference, clip, bounds):
    tracks = {name: [track(reference, frame, x, y, bounds) for frame in clip]
              for name, (x, y) in POINTS.items()}
    return dict(at_max_abs_nose_dx=excursion(tracks),
                tracks={k: summarize(ms) for k, ms in tracks.items()},
                interocular=separation(tracks['left_eye'], tracks['right_eye']),
                blink={eye: blink(reference, clip, POINTS[eye], tracks[eye])
                       for eye in ('left_eye', 'right_eye')})


def compare(control, candidate, symmetric=False):
    frames = dict(control=[], candidate=[])
    errors = dict(control=[], candidate=[], between=[])
    colors = dict(control={}, candidate={})
    digests = {k: hashlib.sha256() for k in frames}
    unique = {k: set() for k in frames}
    for i, (a, b) in enumerate(zip(control, candidate, strict=True)):
        if i == 0:
            if not np.array_equal(a, b):
                raise ValueError('frame_000 RGB pixels differ')
            anchor = a
        errors['between'].append(background_error(a, b))
        for name, rgb in [('control', a), ('candidate', b)]:
            errors[name].append(background_error(anchor, rgb))
            digests[name].update(rgb)
            unique[name].add(hashlib.sha256(rgb).digest())
            frames[name].append(np.asarray(Image.fromarray(rgb).convert('L')))
            if i in (0, 23, 40, 79):
                colors[name][i] = [np.median(rgb[y-4:y+5, x-4:x+5], axis=(0, 1)).astype(int).tolist()
                                   for x, y in COLOR]
    if len(frames['control']) != COUNT:
        raise ValueError(f'expected {COUNT} frames')
    out = dict(version='nex-vigia-motion/1', frames=COUNT, start_rgb_identical=True,
               start_rgb_sha256=hashlib.sha256(anchor).hexdigest(),
               background_mae_rgb8={k: stats(v) for k, v in errors.items()},
               median_rgb9=colors)
    out['start_matches_orilla_eli'] = out['start_rgb_sha256'] == ELI
    reference = frames['control'][0]
    for name, clip in frames.items():
        out[name] = dict(rgb_sha256=digests[name].hexdigest(), unique_rgb_frames=len(unique[name]),
                         jury=analyze(reference, clip, JURY))
        if symmetric:
            out[name]['symmetric'] = analyze(reference, clip, SYMMETRIC)
    return out


def method(symmetric):
    return dict(
        points_xy=POINTS, patch_wh=[19, 15], jury_dx=JURY, dy=[-3, 3],
        symmetric_dx=SYMMETRIC if symmetric else None,
        search='Jurado-luna.md. Screen left to right, top to bottom. Pillow L. '
               'Every frame vs frame 0. Maximize (round(ZNCC,3), dx, dy). '
               'Report unrounded ZNCC at that pixel.',
        samples_frames=SAMPLES, samples_columns=['dx_px', 'dy_px', 'zncc'],
        uncertainty='flat: no ZNCC. tie: multiple rounded maxima. boundary: search limit. '
                    'reverse: inverse match ambiguous or missed origin. Margin vs best peak '
                    'outside 3x3. Small margins suggest competing matches. Flags can overlap.',
        motion='Integer-pixel step and second differences per frame. Quantization adds jitter. '
               'Unflagged triples require three consecutive unflagged points.',
        interocular='Change in horizontal spacing from 84 px, right dx minus left dx.',
        blink_frames=list(BLINK), blink='Eye centers interpolated from frames 8 and 16. '
            'ZNCC and RMS first spatial differences relative to frame 0. '
            'Low texture alone cannot establish eyelid closure.',
        color_xy=COLOR, background_xyxy_exclusive=BACKGROUND,
        background='Mean absolute RGB8 error vs frame 0, and same-frame error between clips.',
        limits='Eli at the dock only. Texture tracking cannot verify identity, pose angle, '
               'lighting setup or generation parameters. No acceptance thresholds.')


def self_test():
    rng = np.random.default_rng(87)
    a = rng.integers(0, 180, size=(80, 160), dtype=np.uint8)

    def moved(dx, dy=0):
        return np.roll(a, (dy, dx), axis=(0, 1))

    def measure(frame, bounds=JURY):
        return track(a, frame, 80, 40, bounds)

    match = measure(moved(7, -2) + 50)
    assert (match.dx, match.dy, match.flags) == (7, -2, ())
    assert abs(match.score - 1) < 1e-12
    assert 'boundary' in measure(moved(26)).flags
    assert measure(moved(-17), SYMMETRIC).dx == -17
    assert measure(moved(-17)).dx != -17
    assert measure(np.zeros_like(a)).flags == ('flat',)
    tile = np.tile(a[:, :4], (1, 40))
    ambiguous = track(tile, tile, 80, 40, JURY)
    assert 'tie' in ambiguous.flags and ambiguous.dx == 24
    straight = [measure(moved(i)) for i in range(17)]
    jump = straight.copy()
    jump[8] = measure(moved(15))
    assert kinematics(straight)['rms_second_diff_px'] == 0
    assert kinematics(jump)['rms_second_diff_px'] > 0
    assert excursion(dict(nose=straight, chin=straight[::-1]))['dx'] == dict(nose=16, chin=0)
    assert separation(straight, jump)['delta_px']['max'] == 7
    blink_frames = [moved(i) for i in range(17)]
    patch(blink_frames[12], 92, 40)[:] = 90
    data = blink(a, blink_frames, (80, 40), straight)
    assert data['zncc'][4] is None and data['gradient_ratio'][4] == 0
    assert data['gradient_ratio'][0] == data['gradient_ratio'][-1] == 1
    assert data['zncc'][-1] > .999
    rgb = np.zeros((512, 512, 3), dtype=np.uint8)
    altered = rgb.copy()
    altered[170:182, 242:260] = 255
    assert background_error(rgb, altered) == 0
    altered[0, 0, 2] = 1
    assert background_error(rgb, altered) > 0
    try:
        compare([rgb], [altered])
    except ValueError as exc:
        assert 'frame_000' in str(exc)
    else:
        raise AssertionError('accepted different initial frames')
    return dict(self_test='ok', shifted_xy=[match.dx, match.dy], tie_dx=ambiguous.dx,
                jump_rms_px=kinematics(jump)['rms_second_diff_px'],
                blink_gradient_ratio=data['gradient_ratio'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clips', nargs='*', type=Path)
    parser.add_argument('--symmetric', action='store_true', help='also search -26 through +26 px')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        if args.clips or args.symmetric or not __debug__:
            parser.error('run --self-test alone with assertions enabled')
        report = self_test()
    else:
        if len(args.clips) != 2:
            parser.error('supply CONTROL CANDIDATE')
        try:
            report = compare(*(sequence(p) for p in args.clips), symmetric=args.symmetric)
            report['method'] = method(args.symmetric)
        except (OSError, ValueError) as exc:
            parser.exit(2, json.dumps(dict(error=str(exc))) + '\n')
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
