# Finger flexion and visible eye detail

[Instructions](../MOTION.md) · [Measurements](summary.json) · [Paired prompts](tokens.jsonl)

## A finger that moves independently of the wrist

| Wrist alone | Index, radius 11 | Index, radius 6 |
|---|---|---|
| ![Wrist](../motion-study/palm/frame_005.png) | ![Distorted middle finger](wide/frame_005.png) | ![Narrower support](narrow/frame_005.png) |

[Metal, wide](wide/preview.mp4) · [Metal, narrow](narrow/preview.mp4) ·
[Different spread](middle/preview.mp4) · [Linux, wide](linux/preview.mp4) ·
[Linux, narrow](linux-narrow/preview.mp4)

The starting coordinates are rounded landmarks of a hand that SD 1.5
generated from seed 334 in the [wrist study](../motion-study/palm).
The inputs are text, noise and numerical controls. No input photo or
post-decode image transform is used. The seed still yields a gray
background instead of the requested slate blue. The end text says
rightward while the explicit negative rotation goes left on screen.
The geometry wins here. Natural-language intent is not verified.

NEX bends the index finger through 8°, 27° and 17° of relative
flexion and spreads it −9°. The three link lengths stay constant in
3D. The hand turns −18° around a calibrated wrist. The worker projects
the finger into the wrist frame and changes the latent sampler and
decoder activations locally. SD 1.5 performs 20 evaluations on the
first frame and six more on each of the five following frames.
The resulting 512 × 512 clip lasts 1.5 seconds at 4 fps, with silent audio.

The previous wrist test found all 21 points and no flags even when the
middle finger visibly widened. The new test samples 17 cross sections
in a fixed coordinate system on each adjacent finger, centered on the
matched wrist-only control. A contiguous color run estimates width.
The test is for high-contrast spread hands with an extended starting pose.
The comparison control is always the Metal wrist-only clip, including
for Linux. All point observations were made on macOS with Apple Vision.

| Take | Max index tip error, px | Max adjacent width difference, px | Seconds | Review |
|---|---:|---:|---:|---|
| Metal 11 | 3.361 | 10 | 62.24 | Reject |
| Metal 6 | 2.731 | 1 | 71.79 | Inspect |
| Metal 8, spread −7° | 3.476 | 4 | 70.89 | Inspect |
| Linux CPU 11 | 3.354 | 10 | 398.44 | Reject |
| Linux CPU 6 | 2.781 | 1 | 309.06 | Inspect |

The supplementary screen flags widths changing by over 4 px, projected
tip errors over 5 px, any joint error over 8 px, other tip drift over
4 px or final independent motion under 8 px. These are experimental
limits for this scale. Original wrist and head thresholds remain intact.
The [selector](../select_digit.py) compares only otherwise matched
takes, reproduces the NEX trajectory, excludes flagged candidates and
returns a human review index or null. See [Metal](metal-selection.json)
and [Linux](cpu-selection.json). It cannot recover actual 3D anatomy
from 2D observations. The back of the hand, collisions, thumb flexion,
grasping and other subjects are untested.

## The same generated adult portrait under different decoder settings

| Surface baseline | Local gain 0.35 | Local gain 0.65 |
|---|---|---|
| ![Control](../surface-study/soft/frame_005.png) | ![Mild](mild/frame_005.png) | ![Higher gain](eyes/frame_005.png) |

[0.35](mild/preview.mp4) · [0.65](eyes/preview.mp4) ·
[0.43 with higher anchor weight](strong/preview.mp4)

All three runs share the six U-Net latent hashes, first PNG and 3D
surface maps of the earlier soft turn. The decoder limits a high-pass
residual using the local range of each channel and visibility of the
eye and mouth. At 0.65 the final near-eye detail ratio rises from
0.79361 to 0.97734. The combined feature detail rises from 0.52395 to
0.61831, clearing the existing 0.55 floor. Mean near-eye absolute
difference over frames 1–5 rises from 0.071477 to 0.078461. At gain
0.35 it is 0.073817. Higher local contrast is not proof of identity.

**All face trials are rejected.** Vision reports a 45° jump. The trial
with anchor weight 0.75 also reverses the estimated yaw. A coarse
estimator cannot distinguish a real discontinuity from quantization
on its own. The frontal instruction gives a three-quarter start, the
far lash is imperfectly hidden and the earring changes shape.

## Reproduce the evidence

Use the same source revision with Python 3.11, NumPy and Pillow.
The optional token measurement also needs tiktoken and the o200k_base
vocabulary. See [motion](../MOTION.md) for fresh renders and observer
setup. The checks below replay stored observations and rebuild the
AVI files from the untouched PNGs. No model download is required.

```sh
python3 -B tests/neural_rig_check.py "$NEX"
python3 -B tests/neural_rig_evidence.py "$NEX"
python3 -B tests/neural_rig_check.py "$NEX" --tokens
```

The example with four custom takes uses 84 input tokens against 201
for four individually packed requests and 628 for the expanded jobs.
It was expanded and compared without rendering. The face and hand
pairs were actually rendered. Counts exclude chat history, the cost
of installing templates, images, tool replies and model inference.

The rendering modules were introduced in ff6a547, with the paired
request tool and bend example at ae39014. See receipt hashes for exact
code, weights, seed, binary, platform and timing. The cross-platform
comparison used local Docker Linux ARM64 with PyTorch stream mode and
MLX on an Apple M4. Linux peak includes cgroup file cache, whereas
Metal peak refers to MLX allocation. The memory numbers are not
directly comparable. No independent Ubuntu execution or release is
certified by these artifacts.

The [ARM64 replay](replay-arm64.log) and [emulated amd64 NEX replay](replay-emulated-amd64.log)
both ran in the same Linux ARM64 Docker environment. Only the NEX
executable changed architecture. The amd64 check exercised the geometry
and rebuilt the movies from archived frames. No amd64 neural inference
was run in this study. The manual GitHub Actions workflow can optionally
render the narrower shot with `render_finger` when available. A queued
run from an earlier commit cannot validate these changes.
