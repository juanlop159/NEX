# Layered motion and 2x still trials

[Run from a brief](../LAYERS.md) · [Check the measurements](../../../tests/neural_temporal_evidence.py)

All original frames start from text and seeded noise, with separately licensed SD 1.5 and TAESD weights. The motion masks were placed by hand after inspecting generated stills. No reference photographs or external generation services were used. The confidence estimator is the only new trained network. It supplies estimates between existing frames.

## Inspect the actual outputs

| Original | Shot and controls | Original inference | Midpoint pass |
|---|---|---|---|
| [![Lighthouse](harbour/frame_000.png)](harbour/preview.mp4) | [Faro](harbour/preview.mp4) · clouds, protected tower, surf | 12 frames, 104.75 s | 23 frames, 8.75 s |
| [![Hummingbird](nectar/frame_000.png)](nectar/preview.mp4) | [Colibrí](nectar/preview.mp4) · two wing cycles, one flower cycle | 13 frames, 94.65 s | 25 frames, 9.79 s |
| [![Pilot](approach/frame_000.png)](approach/preview.mp4) | [Astronauta](approach/preview.mp4) · 17% zoom and 1.8° roll | 12 frames, 77.68 s | 23 frames, 8.96 s |

Each row uses a 6 fps original, a 12 fps preview, and an Apple M4. The preview MP4s are silent H.264 transcodes of the saved PNG sequences. NEX encodes the original AVIs. Durations above are individual wall times with overlapping CPU work, not throughput benchmarks. See each receipt for the job, weights, memory, hashes, timings and layer maps. The first attempt at the [coast](tideline/preview.mp4) sampled up to 160 cells beyond the image, stretching the border. The [initial bird](flight/preview.mp4) had a clipped beak and unstable eye, with up to 211 samples outside. The revised trials have zero outside. Wing masks still drag the background. Water motion is stylized and the gaze change is weak.

Apple Vision reported one face in all 23 frames of the camera push. The largest [eye-center residual](approach/camera.json) from the requested transform was 1.9574 px on a 512 px canvas. The independent observations and reviewer are included. This measures position only. It cannot establish identity or validate anatomy.

## Missing-frame experiment

[Raw results](held-out.json) · [Training](train-v2.log) · [Independent repeat](replay.log) · [Linux replay](linux-validation.log)

The first 21 missing frames across seven development clips were used to evaluate [texture-only training](first-review.json), then [64 more synthetic moving silhouettes](second-review.json). On the hand trial named right, MAE fell from 2.4843 to 2.0960. The left profile regressed from 9.6150 to 10.2167. A [diagnostic cubic colour resampling run](third-review.json) reduced the detail gap but raised mean error. The distributed code uses the second model and bilinear colour sampling. Retraining twice with the recorded software and seed produced identical parameter bytes.

The final evaluation used nine other sequences. Some share subjects or seeds with development, so they do not establish generalization to new identities. The program hides every interior odd frame, reconstructs it from its adjacent original PNGs and assigns it one vote. The neural selector never sees the target. All 29 targets are generated observations rather than a real-world reference dataset. MAE is measured in 8-bit RGB units. Moving pixels have an endpoint mean absolute channel difference of at least 8. Detail gap measures the absolute difference in mean second-difference energy.

| Method | MAE | Moving MAE | MSE | Detail gap |
|---|---:|---:|---:|---:|
| Repeat left | 5.516 | 18.795 | 259.870 | 0.314 |
| Endpoint average | 3.979 | 13.606 | 145.096 | 1.042 |
| Coarse flow | 2.989 | 9.583 | 81.344 | 2.754 |
| Fine flow | 2.956 | 9.578 | 81.718 | 2.418 |
| Learned mixture | 2.848 | 9.383 | 78.807 | 2.424 |

The mixture beat the endpoint average on 23/29 targets and fine flow on 29/29. Detail retention remains an open problem. No commercial model was benchmarked. See [the compact request counts](tokens.jsonl) for exact preset expansion with o200k_base. They exclude tools, responses, inference and the cost of distributing presets.

## High-resolution failures and correction

| Trial | Base | Unconstrained 2x | Conserved 2x | Unconstrained mean absolute area error | Inference time |
|---|---|---|---|---:|---:|
| Helmet | [512²](helmet/base.png) | [Eye discolouration](helmet/image.png) | [1024²](helmet/consistent.png) | 13.87 | 65.81 s |
| Lighthouse | [576×448](lighthouse/base.png) | [Extra tower](lighthouse/image.png) | [1152×896](lighthouse/consistent.png) | 14.31 | 71.2 s |
| Hummingbird | [576×448](hummingbird/base.png) | [Neural](hummingbird/image.png) | [1152×896](hummingbird/consistent.png) | 9.14 | 59.63 s |
| Linux short control | [256²](helmet-cpu/base.png) | [Neural](helmet-cpu/image.png) | [512²](helmet-cpu/consistent.png) | 15.23 | 76.97 s |

Every corrected image recovers every original RGB value exactly when averaged in integer 2×2 blocks. The constrained variant mostly preserves the resampled base, with bounded neural luminance detail. Resolution is a canvas size. These checks cannot certify realism. The small Linux control failed visually even after correction. For the Mac helmet, the largest [landmark center change](helmet/centers.json) fell from 2.7202 to 0.3139 base pixels.

## Portability and reproducibility

The [four-frame CPU shot](linux/preview.mp4) ran from text in local ARM64 Linux Docker, network disabled, with read-only verified checkpoints, four CPUs, 2600 MiB and streamed weights. It took 288.88 s. Peak cgroup usage reached the limit with zero OOM kills. The [host](linux/double.json) and [Linux](linux/double-linux.json) midpoint passes on those same original inputs generated identical PNG and AVI hashes. The Linux harness exercised ARM64 and translated AMD64 NEX executables. This does not establish performance on an external runner. See the manual render_layers input in the Linux full neural render workflow.

All source digests in the receipts are checked against the corresponding implementation. The earlier motion driver is archived byte-for-byte under chord-study for replay of that separate experiment. Never substitute a current driver hash for an old result.

### Matched Linux portrait

After rejecting the short control, the Linux CPU ran the same 512² helmet job as Metal with all 18 steps and restart 11. Both used 46 UNet evaluations, including the four 2x windows. [Base](helmet-linux/base.png) · [Unconstrained](helmet-linux/image.png) · [Conserved](helmet-linux/consistent.png) · [Platform comparison](platforms.json). The ARM64 CPU render took 350.88 s with a 3000 MiB cap and a measured 2805.24 MiB cgroup peak. The subsequent colour check is timed separately. The corrected images differ by 0.674 RGB levels on average, with a maximum difference of 57. Only the deterministic interpolation of an identical source matched exactly. The Linux job uses Docker on the same physical host. The workflow now requests the full portrait on a push changing the workflow file on this beta branch.
