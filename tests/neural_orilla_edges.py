"""Fixed-frame edge diagnostic for Eli, not a face or segmentation model.

All four day-only polylines specify (row, column) in viewer coordinates.
Measure horizontal displacement at the same rows, allowing contrast reversal
at night. A coincident background edge can mimic a silhouette. Report local
detail separately, without translating, scaling or registering images.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

DAY = Path(__file__).resolve().parents[1]/'tools/neural/dupla-study/puerto/day.png'
DAY_SHA = '715df5ab38fb8816e6021a4f2b7ea056dfb70c6b9f9209ab04aa000314ee205f'
BANDS = {
    'ear_left': [(173, 188), (193, 194), (205, 198), (216, 198), (223, 200)],
    'ear_right': [(151, 406), (166, 405), (178, 403), (195, 405), (212, 402), (219, 399)],
    'shoulder_left': [(363, 200), (373, 177), (383, 159), (398, 143),
                      (416, 132), (434, 126), (450, 125)],
    'shoulder_right': [(276, 421), (300, 434), (318, 442), (330, 452), (360, 498)]
}
SEARCH = 5


def read(path):
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw), formats=['PNG']) as image:
        if image.mode != 'RGB' or image.size != (512, 512) or image.is_animated:
            raise ValueError('expected one 512x512 RGB PNG')
        return image.convert('L'), hashlib.sha256(raw).hexdigest()


def gradient(image):
    level = np.asarray(image.filter(ImageFilter.GaussianBlur(1)), dtype=float)
    gy, gx = np.gradient(level)
    return np.hypot(gx, gy), np.stack((gx, gy), axis=-1)


def correlation(a, b):
    a, b = a-a.mean(), b-b.mean()
    norm = np.sqrt(np.sum(a*a)*np.sum(b*b))
    return float(np.sum(a*b)/norm) if norm else None


def peaks(strength, rows, col):
    offsets = np.arange(-SEARCH, SEARCH+1)
    values = strength[rows[:, None], col[:, None]+offsets]
    dx = offsets[values.argmax(axis=1)]
    peak = values.max(axis=1)
    # Ignore adjacent samples of the same transition. Two separate peaks
    # within 10% are ambiguous, even if one is exactly at the expected edge.
    rival = np.where(abs(offsets-dx[:, None]) >= 3, values, 0).max(axis=1)
    return dx, peak, rival >= .9*peak


def band(name, ref, target):
    (a, ga), (b, gb) = ref, target
    ys, xs = np.array(BANDS[name]).T
    rows = np.arange(ys[0], ys[-1]+1)
    cols = np.rint(np.interp(rows, ys, xs)).astype(int)
    # Refine only on the fixed day image. Never seek in the target first.
    cols += a[rows[:, None], cols[:, None]+np.arange(-2, 3)].argmax(axis=1)-2
    origin, height, tied = peaks(a, rows, cols)
    valid = (height >= 2) & (origin == 0) & ~tied
    dx, peak, confused = peaks(b, rows, cols)
    # Require at least 2 luma codes/pixel and 25% of the local day edge.
    weak = valid & (peak < np.maximum(2., .25*height))
    ambiguous = valid & ~weak & confused
    limit = valid & ~weak & ~confused & (abs(dx) == SEARCH)
    available = valid & ~(weak | ambiguous | limit)
    dot = np.sum(ga[rows, cols]*gb[rows, cols+dx], axis=1)
    wrong_angle = available & (abs(dot) < .8*height*peak)
    matched = available & ~wrong_angle
    # Unusable reference rows break a run, rather than count against a result.
    gap = longest = 0
    for missing in valid & ~matched:
        gap = gap+1 if missing else 0
        longest = max(gap, longest)

    side = 1 if name.endswith('left') else -1
    inside = cols[:, None]+side*np.arange(2, 12 if name.startswith('ear') else 24)
    fixed = (rows[:, None], inside)
    return dict(rows=len(rows), reference_rows=int(valid.sum()),
                detail_r=correlation(a[fixed], b[fixed]),
                continuity=float(matched.sum()/valid.sum()) if valid.any() else None,
                matched_rows=int(matched.sum()), longest_gap_rows=longest,
                median_abs_dx_px=float(np.median(abs(dx[matched]))) if matched.any() else None,
                median_dx_px=float(np.median(dx[matched])) if matched.any() else None,
                rejected={k: int(v.sum()) for k, v in
                          [('weak', weak), ('ambiguous', ambiguous), ('range_limit', limit),
                           ('orientation', wrong_angle)]})


def compare(ref, test):
    return {name: band(name, ref, test) for name in BANDS}


def self_test(day, ref):
    same = compare(ref, ref)
    shifted = compare(ref, gradient(Image.fromarray(np.roll(np.asarray(day), 2, axis=1))))
    erased = np.array(day)
    erased[138:232, 359:423] = 127
    blank = compare(ref, gradient(Image.fromarray(erased)))
    for key, row in same.items():
        assert row['reference_rows'] > 0 and row['continuity'] == 1
        assert row['median_abs_dx_px'] == 0 and abs(row['detail_r']-1) < 1e-12
        assert shifted[key]['median_dx_px'] == 2
        if key != 'ear_right':
            assert blank[key] == row
    lost = blank['ear_right']
    assert lost['continuity'] == 0 and lost['detail_r'] is None
    assert lost['median_abs_dx_px'] is None and lost['rejected']['weak'] == lost['reference_rows']
    return dict(identity=same, shift_right_px=2, erased_right_ear=lost)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('files', nargs='*', type=Path)
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if not __debug__:
        p.error('enable assertions')
    if len(args.files) < 2 and not (args.self_test and not args.files):
        p.error('provide day.png and one or more candidates, or --self-test alone')
    day, sha = read(args.files[0] if args.files else DAY)
    if sha != DAY_SHA:
        p.error('requires the original Eli day.png from the Dupla study')
    ref = gradient(day)
    report = dict(day_sha256=sha, search_px=SEARCH, candidates=[])
    if args.self_test:
        report['controls'] = self_test(day, ref)
    for path in args.files[1:]:
        test, code = read(path)
        report['candidates'].append(dict(sha256=code, bands=compare(ref, gradient(test))))
    print(json.dumps(report, allow_nan=False, sort_keys=True))


if __name__ == '__main__':
    main()
