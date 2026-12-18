# Five moving fingers and one shared portrait trajectory

[Try the jobs](../MOTION.md#five-coordinated-chains-and-faster-portrait-comparisons) · [Measurements](summary.json) · [Token counts](tokens.jsonl)

These are short tests on the same generated adult portrait and hand as
the prior studies. All 12 outputs (78 decoded frames including repeated
controls) used SD 1.5 and TAESD, text, seeds and calibrated coordinates.
There are no input photographs, learned video weights, new model downloads
or cloud generation calls. Original threshold failures remain visible.

## Portrait

| Earlier control | Ear and far-eye guidance | 12 frames, same duration |
|---|---|---|
| ![Control](../rig-study/eyes/frame_005.png) | ![Pinned ear](stud/frame_005.png) | ![12 frames](twelve/frame_011.png) |

[Control](../rig-study/eyes/preview.mp4) · [Ear only](ear/preview.mp4) ·
[Both regions](stud/preview.mp4) · [Lower contrast](mild/preview.mp4) ·
[8 fps](twelve/preview.mp4)

The new decoder transports features of the visible ear and its hanging
detail together, keeping their local scale. On the disappearing side,
background context is used where the 3D surface reports low visibility.
Inspect the residual line behind the ear, the brow, nose and jaw.
The prompt still requests a frontal start but produces a three-quarter
view. **Every turn still fails the original pose and yaw checks.**

An independent horizontal search compares patches with frame zero.
It looks for the lowest mean absolute RGB difference, normalized by 255,
and estimates a subpixel location from the nearest three scores. Its
manually chosen boxes only characterize this particular shot. Inspect
[the measurements](stud/track.json) alongside the [pose report](stud/review.json).

| Variation | Max eye step, px | Ear error, last | Earring error, last |
|---|---:|---:|---:|
| Earlier control | 17.334 | 0.073326 | 0.135022 |
| Pinned, 6 frames | 17.334 | 0.013320 | 0.023809 |
| Pinned, 12 frames | 7.983 | 0.013319 | 0.023812 |

The last row uses twice the sampling rate over 1.5 s and 128 U-Net
evaluations instead of 68. Eye travel remains about 55 px. The
smaller step is a sampling result, not evidence of correct 3D yaw or
identity across scenes. The observer still reports a 45° discontinuity.

## Shared computation

Four six-frame decoder variants completed in 81.84 s of timed worker
stages on an M4. They use 68 U-Net evaluations together, compared with
272 required by four independent schedules. The first take accounts
for shared work. All four heads use the same six latent hashes. The
first reproduces the earlier control. The third also matches a freshly
generated standalone job (85.67 s). Tests rebuild both AVI files and
verify the PNGs. To save space, [control](control/receipt.json) refers
to the PNGs in ../rig-study/eyes and [single](single/receipt.json)
refers to the identical images in stud. The four-way comparison is
not a controlled wall-clock or energy benchmark.

The expanded inputs take 946 o200k_base tokens, the four separate
preset edits take 51, dense columns take 61 and the new sparse rows
take 35. Both batch encodings reconstruct identical jobs. Counts assume
the same presets at the executor and exclude output, images, setup and
chat history. A change in any diffusion input prevents sharing.

## Hands

| Rightward wrist only | Five staggered fingers | Adjusted support |
|---|---|---|
| ![Wrist](wrist/frame_005.png) | ![Five chains](right/frame_005.png) | ![Adjusted](fit/frame_005.png) |

[Wrist](wrist/preview.mp4) · [Right](right/preview.mp4) ·
[Adjusted](fit/preview.mp4) · [Linux](linux/preview.mp4) ·
[First left test](fan/preview.mp4) · [Left with wider support](edge/preview.mp4)

All chains start from the NEX palm calibration. Five fingers move
through separate windows. Each projected tip is compared to its own
observed landmark. The first two trials inherited the leftward numerical
rotation from the earlier preset, opposite its text. The positive 18°
command and a matched wrist control address that direction for the
rightward trials. The background remains gray instead of slate blue.

| Backend and take | Max tip error, px | Remaining width flags |
|---|---:|---|
| Metal, left initial | 3.821 | Little finger, thumb |
| Metal, left with larger radii | 3.089 | Thumb |
| Metal, right | 4.937 | Little finger, ring |
| Metal, right adjusted | 4.257 | Little finger |
| Linux ARM64 CPU, right | 4.779 | Little finger, thumb |

**All five articulated trials remain rejected.** The wrist and 21
landmarks alone did not detect these issues. In the [right control](sensitivity-right.json),
a half-pixel shift of the measuring line on the exact same image
changes one width estimate by 21 pixels. A supplemental subpixel
coverage estimate integrates connected color support on both sides
of the finger axis. Its largest response to that perturbation is
1.53 px on the right control and 1.84 on the [left](sensitivity-left.json).
The color weighting was selected on these two controls. Tests also
measure synthetic bars of known width with an adjacent stripe. The
new estimate is diagnostic only. Width thresholds and decisions are
unchanged. All hand observations use Apple Vision on the Mac. The
Linux trial is compared to the Metal wrist control.

## Verification

Run with a trusted build, Python, NumPy and Pillow. Omit the optional
tokenizer unless the o200k_base vocabulary and tiktoken are available.

```sh
python3 -B tests/neural_chord_check.py "$NEX"
python3 -B tests/neural_chord_evidence.py "$NEX"
python3 -B tests/neural_chord_check.py "$NEX" --tokens
```

Linux replay initially differed by 0.00001 in a feature detail ratio
with identical PNGs. Fixing the float32 RGB reduction order eliminated
the discrepancy without modifying the reference outputs. [Initial diff](initial-diff.log)
and [replay](linux-replay.log) are retained. Linux ARM64 Docker ran
on the same Mac with networking disabled and weights mounted read-only.
The right-hand CPU clip used stream mode for 442.92 s, with a peak
cgroup reading of 2600 MiB including file cache and no OOM kills.
MLX allocation and process RSS are different measures. The amd64 NEX
binary was emulated during replay only. External Ubuntu is a separate
gate. Geometry and renderer changes began at 0c141f0, the rightward
requests at aaf9410. See individual receipts for complete fingerprints.
