# Short motion study · Apple M4

[Render instructions](../MOTION.md) · [Measurements](summary.json) · [Input token counts](tokens.jsonl)

## Same generated latent states, different decoder

| First frame | Final without guidance | Final with guidance |
| --- | --- | --- |
| ![base](guided/frame_000.png) | ![soft eyes](unguided.png) | ![guided](guided/frame_007.png) |

[Head tilt preview](guided/preview.mp4) · [Rejected first experiment](tilt/preview.mp4)

Eight frames at 5 fps. The initial tilt was rejected after the observer
reported a 45° yaw jump. The next experiment reduced the requested roll
to −10°, moved the pivot, shortened the radius and restarted later.
The [unguided receipt](unguided-receipt.json) and [guided receipt](guided/receipt.json)
have identical latent hashes for all eight frames. Changing only the
decoder guidance reduced the mean absolute RGB difference of four
eye-aligned patches in the last frame from 0.076335 to 0.038388 on
a 0–1 scale. The patch energy ratio relative to frame zero went from
0.605 to 0.731. Estimated rotation of the eye line reached −9.929°.
Detail still softens and the window bends. This is a small same-shot
inclination, with no evidence of reliable profile turns, recognition,
occlusion handling or identity transfer to new scenes.

## Wrist articulation

| First frame | Joint only | With decoder guidance |
| --- | --- | --- |
| ![hand](palm/frame_000.png) | ![wrist](wrist/frame_005.png) | ![guided hand](palm/frame_005.png) |

[Wrist preview](wrist/preview.mp4) · [Guided preview](palm/preview.mp4)

Six frames at 4 fps. The numerical target is −18° in image coordinates.
The inherited text cue says right, which is ambiguous in this view.
Judge the signed command independently of text adherence. Prompt-only
measured −0.451°. A linear latent restart reached −16.511° but damaged
the wall. With cubic sampling and a spatial constraint this reached
−17.774°. The last-frame mean absolute exterior change outside the
295px radius fell from 9.45 to 0.45 RGB levels. Decoder guidance reached
−18.236°. All six guided frames had 21 confident observed joints and
passed the spread-hand checks. This measures a wrist movement.
Fingertips remain imperfect. Fingers cannot be articulated independently.

## Evidence and limits

The original prompt test and the no-sharing control used commit
a051397. The initial wrist restart used 5e059e4 with a manually
created output subdirectory. The unassisted wrist and tilt experiments
and unguided trial used 98a6413. Guided render sources match deddbb7.
Read the receipt hashes for the precise input files. The palm preset
was added after those sources. The MP4 files are silent viewing copies
made with FFmpeg from NEX's MJPEG AVI. Archived PNGs and Vision
observations allow offline tests without macOS, models or network.

In summary.json, turn/control are two prompt-only versions of the
first portrait. Both failed the yaw requirement. Sailor and amber32
also failed. Wave2 and wrist2 identify the final text-only and joint
trials. Tilt2 is the rejected first tilt. Lean and guide2 are the
paired −10° experiments. CPU and guided-cpu are low-resolution pipeline
checks on macOS, both visually rejected. Full and short count only
minified diagnostic JSON using o200k_base. For the guided portrait the
review fell from 531 tokens to 32 and the preset request took 5 instead
of 169. Setup and inference costs are separate. With both pose strings
provided explicitly, factoring shared words into a scene reduced
92 tokens to 58. No cross-provider billing claim.

```sh
python3 -B tests/neural_temporal_check.py "$NEX"
python3 -B tests/neural_joint_check.py "$NEX"
python3 -B tests/neural_motion_replay.py "$NEX"
python3 -B tests/neural_motion_check.py "$NEX"
python3 -B tests/neural_motion_brief_check.py --tokens
```

The first three tests use Python's standard library. Replay reproduced
all four AVI hashes in Docker on this same Mac with [ARM64](linux-arm64.log)
and [emulated x86-64](linux-amd64.log). The other tests need NumPy and
Pillow or optional tiktoken respectively. Token counting may fetch a
vocabulary if uncached. Full neural rendering off this machine remains
a separate gate. None of these runs trained a temporal model.
