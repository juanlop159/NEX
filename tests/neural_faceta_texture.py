"""Local H3 diagnostic for the two 80-frame Vigía studies. No renderer imports.

Compare like lighting passes. Report native horizontal detail and motion-compensated
gradient error in luma. Read the JSON passed field for the decision.
The common tracking path comes from the control. Displacement >= 0.5 px
counts toward coverage. Steps > 0.04 px count toward temporal p95.
Endpoint equality is local (96 pixels square in luma). A translation is only
an approximation to surface motion.
Photometry, parallax and resampling phase affect the numbers. Neither a pass nor a
high correlation establishes natural skin, identity or full-frame temporal quality.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROI = {"eli": (308, 113, 41, 1), "luz": (285, 108, 51, -1)}
N = 80
# Work in a 96x96 crop centered on the H3 patch. Keep 25 native
# columns for the 24 neighbor differences in each of 20 rows.
CENTER = np.array([[48, 48]], np.float32)
YY, XX = np.indices((20, 25), dtype=np.float32)
XX += 36
YY += 38


def load(folder, actor):
    x, y = ROI[actor][:2]
    paths = [folder / f"frame_{t:03d}.png" for t in range(N)]
    if set(folder.glob("frame_*.png")) != set(paths):
        raise ValueError(f"expected frame_000.png through frame_079.png in {folder}")
    frames = []
    for path in paths:
        with Image.open(path) as im:
            if im.format != "PNG" or im.size != (512, 512) or im.mode != "RGB":
                raise ValueError(f"expected RGB PNG at 512x512: {path}")
            frames.append(np.array(im.crop((x-36, y-38, x+60, y+58)).convert("L")))
    return np.stack(frames)


def register(ref, frame):
    # Global peak in a bounded search then subpixel LK from the peak.
    # Always track from 000, never accumulate successive estimates.
    score = cv2.matchTemplate(frame[18:79, 17:80], ref[36:61, 34:63],
                              cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(score)
    guess = CENTER + np.array([[x-17, y-18]], np.float32)
    options = dict(winSize=(29, 25), maxLevel=0)
    pos, valid, _ = cv2.calcOpticalFlowPyrLK(
        ref, frame, CENTER, guess, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **options)
    if not valid.item() or not np.all(np.abs(pos-CENTER) <= 16):
        return np.zeros(2, np.float32), False, peak
    back, valid, _ = cv2.calcOpticalFlowPyrLK(
        frame, ref, pos, CENTER.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **options)
    reliable = peak >= .65 and valid.item() and np.linalg.norm(back-CENTER) <= .5
    return (pos-CENTER)[0], bool(reliable), peak


def grad(patch):
    return np.diff(patch.astype(np.float32), axis=1)


def project(frame, x, y, displacement):
    # Only the reference (or previous frame) is sampled, exactly once.
    return grad(cv2.remap(frame.astype(np.float32), x-displacement[0],
                          y-displacement[1], cv2.INTER_LANCZOS4))


def corr(a, b):
    a, b = a-a.mean(), b-b.mean()
    return float(np.sum(a*b) / max(float(np.linalg.norm(a)*np.linalg.norm(b)), 1e-8))


def pct(values, q):
    return float(np.percentile(values, q)) if len(values) else None


def compare(base, candidate, actor):
    x, y, turn, direction = ROI[actor]
    tracks = [[register(base[0], f) for f in seq] for seq in (base, candidate)]
    motion, other = [np.array([v[0] for v in track]) for track in tracks]
    mismatch = np.linalg.norm(other-motion, axis=1)
    moving = np.linalg.norm(motion, axis=1) >= .5
    active = np.linalg.norm(np.diff(motion, axis=0), axis=1) > .04
    anchor = grad(base[0, 38:58, 36:61])
    detail0 = float(np.abs(anchor).mean())
    rms0 = float(np.sqrt(np.mean(anchor**2)))
    if detail0 < 1:
        raise ValueError("insufficient reference texture")
    result = dict(actor=actor, xy=[x, y], turn=turn, anchor=detail0,
                  shift=motion[turn].tolist(), motion_frames=int(moving.sum()),
                  active_pairs=int(active.sum()), max_track_error=float(mismatch.max()))
    for key, seq, track in zip(("base", "candidate"), (base, candidate), tracks):
        detail, fidelity, jitter = [], [], []
        for i, d in enumerate(motion):
            dx, dy = np.rint(d).astype(int)
            gx, gy = XX+float(dx), YY+float(dy)
            native = grad(seq[i, 38+dy:58+dy, 36+dx:61+dx])
            detail.append(float(np.abs(native).mean()) / detail0)
            fidelity.append(corr(native, project(base[0], gx, gy, d)))
            if i:
                prev = project(seq[i-1], gx, gy, d-motion[i-1])
                jitter.append(float(np.sqrt(np.mean((native-prev)**2))) / rms0)
        detail, jitter = np.array(detail), np.array(jitter)
        in_band = (detail > .90) & (detail <= 1.10)
        result[key] = dict(
            low_confidence=[i for i, (_, ok, _) in enumerate(track) if not ok],
            min_peak=min(v[2] for v in track), turn_ratio=float(detail[turn]),
            turn_detail=float(detail[turn]*detail0),
            in_band=float(in_band[moving].mean()) if moving.any() else 0.,
            range=[float(detail.min()), float(detail.max())],
            fidelity_turn=fidelity[turn], fidelity_min=min(fidelity),
            fidelity_worst=int(np.argmin(fidelity)), fidelity_p05=pct(fidelity, 5),
            active_p95=pct(jitter[active], 95),
            return_p95=pct(jitter[active & (np.arange(1, N) > turn)], 95),
            still_max=pct(jitter[~active], 100), worst_pair_end=int(jitter.argmax()+1))
    b, c = result["base"], result["candidate"]
    checks = dict(
        endpoints=np.array_equal(base[[0, -1]], candidate[[0, -1]]),
        confidence=not b["low_confidence"] and not c["low_confidence"],
        motion=bool(direction*motion[turn, 0] > 5 and mismatch.max() <= .5),
        turn=.90 < c["turn_ratio"] <= 1.10,
        improved=abs(c["turn_ratio"]-1) < abs(b["turn_ratio"]-1),
        coverage=c["in_band"] >= .95,
        fidelity=c["fidelity_min"] >= .6 and c["fidelity_p05"] >= b["fidelity_p05"]-.03)
    for key in ("active_p95", "return_p95", "still_max"):
        checks[key] = c[key] is not None and c[key] <= 1.10*b[key]+.02
    result.update(checks=checks, passed=all(checks.values()))
    return result


def self_test():
    rng = np.random.default_rng(253)
    texture = cv2.GaussianBlur(rng.normal(128, 30, (96, 96)).astype("f"), (5, 5), .8)
    path = np.interp(np.arange(N), [0, 12, 34, 45, 68, 79], [0, 0, 8, 8, 0, 0])
    good = np.stack([np.roll(texture, round(d), axis=1) for d in path]).astype("uint8")
    control = good.copy()
    for i in np.flatnonzero(path >= .5):
        control[i] = cv2.GaussianBlur(good[i], (5, 5), .7)
    noisy = good.copy()
    noisy[1:-1] = np.clip(good[1:-1]+rng.normal(0, 12, good[1:-1].shape), 0, 255)
    frozen = np.repeat(good[:1], N, axis=0)
    flicker = good.copy()
    flicker[1:-1:2] = np.roll(good[1:-1:2], 1, axis=1)
    harsh = np.clip(2*good.astype("f")-control, 0, 255).astype("uint8")
    cases = [("restored", good, None), ("unchanged", good, "improved"),
             ("excess", harsh, "turn"),
             ("blur", control, "turn"), ("noise", noisy, "fidelity"),
             ("frozen", frozen, "motion"), ("flicker", flicker, "active_p95")]
    for label, sequence, reject in cases:
        report = compare(good if label == "unchanged" else control, sequence, "eli")
        if (not reject and not report["passed"]) or (reject and report["checks"][reject]):
            raise RuntimeError((label, report))
    # A fractional translation must also work in the opposite direction.
    # Check displacement independently against the known trajectory.
    fractional = np.interp(np.arange(N), [0, 12, 34, 52, 68, 79], [0, 0, 8, 8, 0, 0])
    clean = np.stack([
        cv2.warpAffine(texture, np.array([[1., 0., -d], [0., 1., 0.]]), (96, 96),
                       flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
        for d in fractional]).astype("uint8")
    blurred = clean.copy()
    for i in np.flatnonzero(fractional >= .5):
        blurred[i] = cv2.GaussianBlur(clean[i], (5, 5), .7)
    report = compare(blurred, clean, "luz")
    error = max(float(np.linalg.norm(register(clean[0], f)[0]+[d, 0]))
                for f, d in zip(clean, fractional))
    if not report["passed"] or error > .1:
        raise RuntimeError(("subpixel", error, report))
    return {"self_test": [case[0] for case in cases]+["subpixel"],
            "subpixel_max_error": error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, nargs="?")
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--actor", choices=ROI, default="eli")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.self_test:
        report = self_test()
    elif args.base and args.candidate:
        base = load(args.base, args.actor)
        other = base if args.base == args.candidate else load(args.candidate, args.actor)
        report = compare(base, other, args.actor)
    else:
        parser.error("supply BASE CANDIDATE or --self-test")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
