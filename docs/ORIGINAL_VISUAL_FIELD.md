# Original visual field — independent learning experiment

This is an isolated, weight-free-at-start coordinate MLP. It does not
invoke Stable Diffusion, CLIP, TAESD, pretrained checkpoints, image
references, a remote inference API, or third-party ML training packages.
The training target is a deterministic synthetic colored moving spot
computed in NEX. It is supervised synthetic-data regression, not a
text-to-image diffusion model, not a general world model, and not
evidence of competitive visual quality.

The input features are [1,x,y,t,xy,xt,yt,x²,y²]. Six softsign hidden
units feed three linear RGB outputs; 54 hidden parameters and 21 output
parameters total 75 trainable scalars. The code implements seeded
initialization, analytic reverse gradients and sequential SGD. The
training coordinates are an 8x8 grid with t=-1,0,1. Evaluation uses
a distinct 6x6 grid with t=-0.5,+0.5. The three rendered frames use
t=-0.5,0,+0.5, so two times are withheld from training. RGB is clipped
and rounded only for rendering. No external data is read.

In a fresh directory, using a compatible NEX executable:

    nex run /path/to/NEX/tools/creator_original_field.nex -1 17 1200 16
    nex run /path/to/NEX/tools/creator_original_field.nex 0 17 1200 16
    nex run /path/to/NEX/tools/creator_original_silence.nex 3 24
    nex movie . 24 3 original.avi

Mode -1 admits parameters without writing. Mode 0 prints initial held-out
MSE, final held-out MSE, final training-time evaluation MSE, then the
75 learned parameters; it writes three RGB PNGs. No checkpoint reuse
is implemented. The silence tool explicitly creates the 6000-sample
per-channel soundtrack required for the existing AVI muxer.

## Provenance boundary

The parallel Vision lane in #66 implements NEX inference with original
external SD1.5 U-Net, CLIP and TAESD checkpoints; text-only jobs do not
require a reference image, but still require pretrained weights and
tokenizer assets. Optional Go/Accelerate execution and Python launcher
are disclosed in VISION.md. Keep these results separate from procedural
and from-scratch NEX results. The independent Python numerical oracles
here are test-only. The original field uses a frozen Linux NEX host,
not proof of a fully self-hosted compiler/runtime implementation.

## Evidence

Frozen NEX 0.0.18 binary SHA256
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.
All ten new NEX source blobs in this research block were matched to
GitHub. Isolated local run/interpret execution (not clean-build CI).
Seed 17, 1200 SGD updates, 16x16 three frames: held-out MSE before
0.20631985714486756, after 0.006529636177645066; training-time
evaluation MSE 0.005579120922864682. Printed weights and three PNGs
identical across routes. All 75 gradient components compared against
independent central finite differences, max absolute discrepancy
3.9635610765698104e-11. Both routes returned identical gradients.
Eight invalid field jobs refused with no PNG written, preflight passed.

The NEX movie command produced a 16x16, 24 fps, three-frame MJPEG AVI
with 48 kHz stereo PCM silence (SHA256
ac3cbaf8ccf9c44bb2f2cceee19ab66b57e430bc5b939c1e8c7c43bbe0).
The three PNG SHA256 values:
1768867870162cd8a063d89aae4cf260dd26a6e0b099aa9182ea0270572b4cdd
31cb0614be17ddb08f34926b240f98288710d98de02668b89b46bbc659f7b971
4ce77757e70f1f576e60468d3583f1dd97661e04154aae5c0ffc8a3abb349a3b.

Full hosted test driver, clean Linux/macOS ARM64 CI, native backend,
learned text conditioning, larger data/model training and quality
evaluation remain pending. No changes to default dispatch or Vision.
