# Local Linux inference and learned portrait motion · experimental

[Linux setup](../DOCKER.md) · [Motion and compact input](../MOTION.md) · [Linux movie](linux-movie/preview.mp4) · [Metal movie](cubic/preview.mp4) · [Metal with 10% history](soft/preview.mp4)

## Text to image inside Linux

| Generated base | Edit intended for hand | Same edit with a protected face |
|---|---|---|
| ![Base](linux-full/image.png) | ![Hand experiment](linux-full/region-2.png) | ![Protected facial rectangle](linux-lock/region-2.png) |

The two ARM64 Docker jobs each generated the complete 384 × 448 base
and two regional candidates with 16 + 9 + 10 U-Net evaluations. Both
used the same verified SD 1.5 and TAESD files, text, seed, initial
noise and initial latent. The unprotected run at 4e269ac took 156.18 s
and reached 2,495,221,760 bytes of cgroup memory including cache. The
protected run at 3da4772 took 170.84 s and reached the 2,726,297,600-byte
limit without an OOM kill. Both shared the machine with other work.
These were Linux containers on an Apple M4, with inference networking
disabled. No external Linux host is certified by this study.

The unprotected hand edit changed 3,916 pixels inside the comparison
face rectangle. The protected run changed zero. This tests a manually
placed rectangular constraint. The hand is still incomplete and the
hand edit failed structural review both times (core SSIM 0.328 and
0.380, minimum 0.40). The face edits require manual review. The gray
sweater and the hand position also miss parts of the original prompt.

[Component tests](fp64.log) compare CPU stream mode with the independent
small FP64 reference. [Package versions](linux-arm64-packages.txt) are
for Linux ARM64. Model licenses and machine requirements remain separate.
Do not redistribute checkpoints with these artifacts.

## One subject across a turn

| #177 | Local motion, 25% history | Local motion, 10% history |
|---|---|---|
| ![Previous](../profile-study/bounded/frame_005.png) | ![25 percent](cubic/frame_005.png) | ![10 percent](soft/frame_005.png) |

The M4 trials share the first generated frame. The frontal instruction
still yields a three-quarter start. The pose estimate jumps from −45°
to −90°. Its quantization cannot establish a smooth or exact trajectory.
All Metal trials are **rejected**. Watch the far eyelash, bridge, jaw
and earring. No face recognition or physical reconstruction is claimed.

| M4 condition | Largest eye/lip step, px | Mean near-eye difference | Mean eye detail vs start | Last yaw |
|---|---:|---:|---:|---:|
| #177 | 21.137 | 0.108884 | 0.807 | −90° |
| New, history disabled | 17.072 | 0.070678 | 0.822 | −45° |
| New, history 0.25 | 18.159 | 0.076893 | 0.765 | −90° |
| New, history 0.10 | 16.867 | 0.071477 | 0.808 | −90° |

The three history trials differ only by the scalar on the same
665734f rendering code. The 10% trial is the most promising here,
with a 20.2% smaller maximum landmark step and 34.4% smaller mean
visible-eye patch difference than #177. The multi-patch detail gate
still fails. Lower differences alone reward a frozen pose. See
[metric definitions](../profile-study/README.md) and
[observations and resource use](summary.json). The two earlier trials
at [3da4772](first/preview.mp4) and [3312f92](orbit/preview.mp4) failed
to reach the requested observed angle. Compare [no history](staticprior/preview.mp4).

## Mechanisms studied

[First Order Motion Model](https://arxiv.org/abs/2003.00196) separates
appearance and local motion with occlusion handling. [LivePortrait](https://arxiv.org/abs/2407.03168)
motivated controls for distinct facial regions. [TokenFlow](https://arxiv.org/abs/2307.10373)
studies propagation in feature space. NEX implements its own analytic
3D projections, local controls, visibility and motion correspondence.
A small, bounded fraction of the preceding latent and decoder features
is reused. A hidden eye receives a nearby cheek prior and the network
can regenerate that region. The input is text and noise. No reference
photograph, video, author code or weights from those papers enter
this experiment. The networks are trained still-image components.
There is no trained temporal generator.

## Reproduction

From a trusted checkout with the dependencies above and NEX pointing to
the local executable, these tests use recorded media or synthetic tensors.
The token test needs the cached o200k_base encoding. Replaying observations
requires NumPy and Pillow. Vision observations were made on macOS after
generation. No Vision library was required in the Linux container.

```sh
python3 -B tests/neural_stream_check.py
python3 -B tests/neural_surface_check.py "$NEX"
python3 -B tests/neural_surface_evidence.py "$NEX"
python3 -B tests/neural_pack_check.py --tokens
```

[Exact token counts](tokens.jsonl) apply to compact JSON with a matching
installed template. Describing a new angle pair takes 12 instead of
25 tokens. In a separate custom scene, 69 tokens reproduce the same
194-token job. This excludes the conversation and neural inference.

## Paired Linux and Metal run

The full [Linux CPU clip](linux-movie/receipt.json) took 423.81 s
including startup and encoding. Peak process RSS was 2,532,651,008
bytes. The container reached its 2,600 MiB cap including cache, with
zero OOM kills. The [Metal clip](cubic/receipt.json) took 80.39 s.
Both used commit 665734f, the same six-frame job at 448 × 512 with
25% temporal history, tokenized inputs, weights, initial noise,
projection and local motion map hashes. Their six latent hashes differ.
The [mean absolute RGB difference](cross.json) is 0.3393 levels out of
255 over the original PNGs. Both ran on the same physical Mac with
overlapping work. Neither is an independent server benchmark.

The Linux clip was rejected for detail loss, insufficient observed
rotation and a missed target. Vision reported −45° throughout that
clip, even though the near-eye center moved and the two videos look
similar. Do not infer actual yaw from this disagreement. A continuous,
independent pose measurement remains necessary. Keep both failures.
