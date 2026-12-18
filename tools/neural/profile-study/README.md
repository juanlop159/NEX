# Studio turn · rejected quality experiment

[Instructions](../MOTION.md) · [Control MP4](left/preview.mp4) · [One-source MP4](bounded/preview.mp4) · [All measurements](summary.json)

| Same first frame | Text alone, frame 5 | Head guidance, frame 5 |
|---|---|---|
| ![Starting view](left/frame_000.png) | ![Different hair and earring](left/frame_005.png) | ![Profile experiment](bounded/frame_005.png) |

The generated adult has no input photograph. Both runs use SD 1.5,
TAESD, MLX on an Apple M4, the same prompts, guidance, noise, seed 74,
18-step schedule, first latent and first PNG. The request for a frontal
start failed. The observer estimated −45° and the head was manually
calibrated to that result. The final pose estimate was −90° in both.
Six distinct frames at 448 × 512 and 4 fps give 1.5 seconds of footage.
The source hashes in both receipts match the renderer in 2ec9ed0.
The silent MP4 previews were produced with FFmpeg from the NEX AVI.

| One run per method | Text control | One source, bounded stretch |
|---|---:|---:|
| U-Net calls | 108 | 68 |
| Elapsed seconds | 100.87 | 68.96 |
| MLX peak bytes | 3307952362 | 3307952362 |
| Process RSS peak bytes | 1452261376 | 1671626752 |
| Largest observed eye or mouth step, px | 54.762 | 21.137 |
| Mean visible eye patch difference | 0.143418 | 0.108884 |
| Mean mouth patch difference | 0.108429 | 0.081723 |
| Mean eye detail relative to start | 1.022 | 0.807 |
| Mean left edge difference | 0.066109 | 0.008079 |

The largest step is the maximum Euclidean displacement of either
landmark center over adjacent frames. Compare frames 1–5 to frame 0
using absolute RGB differences divided by 255. Patches measure 32 × 24
around the screen-right eye and 48 × 24 around the mouth. The left edge
uses a 32-pixel strip. Eye detail uses mean absolute second differences
in luminance. It falls despite the smaller patch differences. A frozen
subject could score well on movement or pixel differences. Neither signal
proves identity. The memory measures overlap and must not be summed.

Both reviews rejected the jump in observed yaw. The observer only reported
−45° and −90° here. Its last change in the guided shot coincided with
a small interframe RGB difference of 0.002988. These observations cannot
establish a continuous measured angle. Eye geometry also became unreliable
in the guided shot. The far eyelash, nose, lip contour and ear need work.
The bun and earring are more stable. Hold out new faces, scales and camera
angles before claiming generalization. The worker uses still networks
with geometric guidance and has no learned temporal model.

## Earlier attempts

- [control](control/preview.mp4) used the wrong-way right-facing prompt
  at fd591f8. The actual pose faced screen left.
- [trial](trial/preview.mp4) at 9d5f21e doubled the silhouette.
  [history](history/preview.mp4) at 5d27078 reduced the overlap and
  retained a jump. Both generated two different subjects. Their first
  and last frames match control. See the receipts for endpoint hashes.
- [pivot](pivot/preview.mp4) at d6ff750 switched to the corrected
  left-facing cue and a single generated source. Hair stretched.
  [cap](cap/preview.mp4) at a55c4de stabilized the back of the head
  but stretched the ear. The current pivot preset produces the method
  in bounded. Use left as its control.

## Repeat the checks

After building, point NEX to the appropriate binary. The first two
commands require only Python's standard library and NEX. They check
geometry and re-encode the archived pixels, respectively. The next
checks use NumPy and Pillow. Token counting additionally requires
tiktoken and the cached o200k_base encoding.

```sh
python3 -B tests/neural_profile_check.py "$NEX"
python3 -B tests/neural_motion_replay.py "$NEX" --profile
python3 -B tests/neural_studio_check.py "$NEX"
python3 -B tests/neural_head_guide_check.py --tokens
python3 -B tools/neural/profile_review.py tools/neural/profile-study/bounded --facing left
```

On local Linux ARM64 and emulated x86-64 the projection checks passed
and both AVI hashes matched. Full model inference on an independent
Linux machine remains pending. Small CPU jobs ran on macOS with
PyTorch 2.12.0. They test execution only.

[Token counts](tokens.jsonl) use compact JSON with the exact preset
installed. The pivot request is 5 input tokens for a 202-token job.
The custom views request uses 25 instead of 65 tokens for its equivalent
scalar edits. The test requires byte-identical job expansions. These
measurements exclude conversation context, model inference and billing.
