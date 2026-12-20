"""Independent world-space oracle for finite binocular targets in fixation.nex."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

PROGRAM = Path(__file__).resolve().parents[1] / 'tools/lumen/fixation.nex'
EYES = np.array([[-.5, 0., 0.], [.5, 0., 0.]])
EDGE = (0., 53/512, .5, 459/512, 1.)  # Exact samples of the four-frame quintic.


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rotation(i, j, angle):
    r = np.eye(3)
    r[i, i] = r[j, j] = np.cos(angle)
    r[j, i], r[i, j] = np.sin(angle), -np.sin(angle)
    return r


def stage(frame, roll):
    """Forward mesh map, including both the moving ear pivot and static roll."""
    yaw, pitch, lean = np.deg2rad(frame[1:4])
    screen = rotation(0, 1, roll)
    head = screen @ rotation(0, 1, lean) @ rotation(2, 1, pitch) @ rotation(2, 0, yaw)
    center = screen @ [frame[21], frame[22] + .42, 0.] + head @ [0., -.42, .94]
    return head, center


def triangulate(eyes, rays):
    # Closest approach on the two *forward* rays, measured in eye separations.
    system = np.column_stack([rays[0], -rays[1]])
    lengths, _, rank, _ = np.linalg.lstsq(system, eyes[1] - eyes[0], rcond=None)
    assert rank == 2 and min(lengths) > 0
    hits = eyes + lengths[:, None] * rays
    return hits.mean(axis=0), float(np.linalg.norm(hits[0] - hits[1]))


def scene(role):
    score = [[0, 10, 0, 0], [10, 20, 1, 75], [21, 30, 0, 100],
             [32, 43, 0, 37], [44, 52, 0, 88], [53, 61, 0, 10]]
    marks = [[1, 0, 6], [], [], [-2, 1, 5], [4, 0, 8], [-4, -2, 80]]
    frames, sources = [], []
    for k in range(64):
        q = k - 2
        source = np.array([np.cos(.37*q), .25*np.cos(.73*q), 6 + 2*np.sin(.23*q)])
        sources.append(source)
        # A cut for the other actor after the last cue. Two distinct moving lamps.
        frame = [role if k <= 61 else 1-role, 30*np.cos(.47*q), 10*np.cos(.31*q),
                 12*np.sin(.19*q), 0., *unit(source - EYES).ravel(),
                 *unit(np.array([np.sin(.28*k), -.74, .87])), .8, .043,
                 *unit(np.array([1.63, -.66, .54])), .33, .076,
                 .15*np.sin(.27*q), .06*np.sin(.53*q)]
        frames.append(frame)
    return [frames, .19*role, [.095, -.064], -1, -1, role, [2.1, 2.9], [64, score], marks], sources


def execute(exe, tmp, job, invalid=None):
    (tmp / 'fixation.json').write_text(json.dumps(job, allow_nan=False))
    outputs = []
    for mode in ('run', 'interpret'):
        p = subprocess.run([exe, mode, PROGRAM], cwd=tmp, capture_output=True, timeout=30,
                           env=dict(os.environ, NEX_NO_UPDATE='1'))
        if invalid is not None:
            assert p.returncode > 0 and b'panic' not in p.stderr.lower(), (mode, invalid, p.stderr)
        else:
            assert p.returncode == 0, (mode, p.stderr)
            outputs.append(p.stdout)
    if invalid is None:
        assert outputs[0] == outputs[1], 'engines disagree'
        lines = outputs[0].splitlines()
        assert all(line.startswith(b'[') and line.endswith(b']') for line in lines)
        data = np.array([line[1:-1].split() for line in lines], dtype=float)
        assert data.shape == (len(job[0]), 18 if len(job) >= 8 else 17)
        assert np.isfinite(data).all()
        return data


def check(exe, tmp, role):
    job, sources = scene(role)
    frames, roll, tilt, _, _, _, _, (ambient, score), marks = job
    control = [[row[:21] for row in frames], *job[1:8]]
    old = execute(exe, tmp, control)
    # Compare each unmarked kind with its original six- or seven-field job.
    for first, last, kind, _ in score[1:3]:
        single = [*control[:3], first, last, role, *control[6:6+kind]]
        original = execute(exe, tmp, single)
        np.testing.assert_array_equal(old[first:last+1, :17], original[first:last+1])
    out = execute(exe, tmp, job)
    np.testing.assert_array_equal(out[:, 6:], old[:, 6:])  # Lamps, weight and exposure.
    changed = np.zeros(len(frames), dtype=bool)
    ramps = plateaus = 0
    axis = miss = gap = triple = split = 0.
    for (left, right, _, power), mark in zip(score, marks, strict=True):
        if not mark:
            continue
        goal = np.array(mark) + [0, 0, .94]
        for k in range(left, right+1):
            w = EDGE[min(k-left, right-k, 4)]
            assert out[k, 16] == w and out[k, 17] == ambient + w*(power-ambient)
            if w == 0.:
                continue
            changed[k] = True
            head, center = stage(frames[k], roll)
            eyes = center + EYES @ head.T
            rays = np.stack([head @ rotation(0, 1, t) @ ray
                             for t, ray in zip(tilt, out[k, :6].reshape(2, 3), strict=True)])
            # Construct ONE point in the shot, interpolating by reciprocal range.
            # The input source is known by construction, never estimated from the rays.
            start = center + head @ sources[k]
            a, b = (1-w)/np.linalg.norm(start-center), w/np.linalg.norm(goal-center)
            target = goal if w == 1 else start + (goal-start)*(b/(a+b))
            hit, separation = triangulate(eyes, rays)
            gap = max(gap, separation)
            triple = max(triple, abs(float((eyes[1]-eyes[0]) @ np.cross(*rays))))
            axis = max(axis, float(np.linalg.norm(rays-unit(target-eyes), axis=1).max()))
            miss = max(miss, float(np.linalg.norm(hit-target)))
            plateaus += int(w == 1)
            ramps += int(w < 1)
            if role == 0 and k == 2:
                # Negative control at yaw 30, pitch 10, S=(1,.25,6), w=.5.
                # Blending unit rays separately misses even with a perfect input.
                bad = unit(unit(start-eyes) + unit(goal-eyes))
                _, split = triangulate(eyes, bad)
                assert split > .03
    np.testing.assert_array_equal(out[~changed], old[~changed])
    assert ramps == 24 and plateaus == 9
    assert axis < 1.e-13 and triple < 1.e-13 and gap < 1.e-12 and miss < 1.e-10
    return dict(frames=len(frames), unchanged=int((~changed).sum()), ramps=ramps,
                plateaus=plateaus, axis=axis, triple=triple, gap=gap, miss=miss,
                control_gap=split)


def rejects(exe, tmp):
    job, _ = scene(0)
    job[0] = job[0][:9]
    job[7][1] = [[0, 8, 0, 60]]
    job[8] = [[-3, 0, 6]]
    execute(exe, tmp, job)  # The unmodified nine-frame fixture must succeed.
    cases = [((8,), value) for value in ([], [[]], [[], []], [[1, 0, 6], []])]
    cases += [((8, 0), value) for value in
              ([1], [1, 0], [1, 0, 6, 1], [5, 0, 20], [-5, 0, 20], [0, 3, 20],
               [0, -3, 20], [0, 0, 4], [0, 0, 81], [2, 2, 5], [.5, 0, 6],
               [0, .5, 6], [0, 0, 6.5], [True, 0, 6], [0, None, 6], ['1', 0, 6])]
    first = job[0][0]  # Validation must still run at weight zero.
    cases += [((7, 1, 0, 2), 1), ((6,), []), ((6,), [0, 2]), ((6,), [3, 10]),
              ((0, 0), first[:21]), ((0, 0), first + [0]), ((0, 0, 21), -1.01),
              ((0, 0, 22), 1.01), ((0, 0, 22), {}), ((0, 0, 21), False), ((0, 0, 5), 2),
              ((0, 0, 20), 0), ((0, 0, 0), 1), ((0, 4, 4), 1)]
    active = job[0][2]
    for pair in (active[8:11]*2, active[8:11]+active[5:8], active[5:8]+[0., 0., 1.]):
        cases.append(((0, 2), active[:5]+pair+active[11:]))
    # At full weight only the right ray falls below z=.25.
    end = job[0][4]
    cases.append(((0, 4), [0, 39, 0, 0, *end[4:21], 1, 0]))
    for path, value in cases:
        bad = deepcopy(job)
        row = bad
        for index in path[:-1]:
            row = row[index]
        row[path[-1]] = value
        execute(exe, tmp, bad, invalid=(path, value))
    return len(cases)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex', type=Path)
    exe = parser.parse_args().nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        runs = [check(exe, tmp, role) for role in (0, 1)]
        summary = {key: sum(r[key] for r in runs) for key in ('frames', 'unchanged', 'ramps', 'plateaus')}
        for key in ('axis', 'triple', 'gap', 'miss', 'control_gap'):
            summary[key] = max(r[key] for r in runs)
        print(json.dumps(dict(engines=2, **summary, rejected_per_engine=rejects(exe, tmp)),
                         separators=(',', ':')))
