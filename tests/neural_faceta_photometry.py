"""Separate light-induced tracking drift from motion. Diagnostic only.

This never changes the H3 gate or re-registers a failed frame. Compare the
same fixed control trajectory before and after lighting. A change in the
apparent displacement of a take relative to its own finish is not proof
that geometry changed.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

from neural_faceta_texture import load, register, grad, corr, project, ROI, XX, YY


def diagnostic(raw, lit, path, actor):
    turn = ROI[actor][2]
    tracks = [[register(seq[0], frame) for frame in seq] for seq in (raw, lit)]
    delta = np.array([b[0] - a[0] for a, b in zip(*tracks)])
    drift = np.linalg.norm(delta, axis=1)
    result = dict(apparent_shift_at_turn=delta[turn].tolist(),
                  peak_shift=float(drift.max()), peak_tick=int(drift.argmax()),
                  unreliable=[[i for i, (_, ok, _) in enumerate(row) if not ok]
                              for row in tracks])
    for key, seq in [('take', raw), ('night', lit)]:
        src = seq[0]
        scale = float(np.abs(grad(src[38:58,36:61])).mean())
        if scale < 1:
            raise ValueError('insufficient reference texture')
        detail, fidelity = [], []
        for frame, d in zip(seq, path):
            x, y = np.rint(d).astype(int)
            g = grad(frame[38+y:58+y,36+x:61+x])
            detail.append(float(np.abs(g).mean()) / scale)
            fidelity.append(corr(g, project(src, XX+float(x), YY+float(y), d)))
        result[key] = dict(turn_ratio=detail[turn], turn_correlation=fidelity[turn],
                           minimum_correlation=min(fidelity))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('control', type=Path)
    p.add_argument('control_night', type=Path)
    p.add_argument('session', type=Path)
    p.add_argument('--actor', choices=ROI, required=True)
    a = p.parse_args()
    cv2.setNumThreads(1)
    raw = load(a.control, a.actor)
    path = [register(raw[0], frame) for frame in raw]
    if not all(item[1] for item in path):
        p.error('unreliable control before lighting')
    motion = [item[0] for item in path]
    reference = diagnostic(raw, load(a.control_night, a.actor), motion, a.actor)
    current = diagnostic(load(a.session/'take', a.actor), load(a.session/'night', a.actor),
                         motion, a.actor)
    print(json.dumps(dict(actor=a.actor, track='unlit control', control=reference,
                          session=current), allow_nan=False))
