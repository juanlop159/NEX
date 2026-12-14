# Trainable latent flow research (experimental)

This is a small trainable neural generative reference, not a pretrained
frontier model. It is implemented in NEX with a scalar differentiable
MLP, two nonlinear codec halves and a learned conditional velocity.
No inference API, Python runtime or external ML library is used by the
NEX programs. The test harness uses Python standard library only.

The goal is to build a correctness reference before scaling to learned
attention, spatial/temporal convolution, larger latent token grids and
efficient accelerator kernels. The existing pretrained SD/image path
is separate and is not replaced by this experiment.

## Layout and training

latent-training.json and latent-heldout.json use the same strict
nex-latent-clips/1 schema: clips (1..8), frames (1..4), width/height
(even, 2..8), conditions_q1000 (two numeric conditioning coordinates
per clip, -1000..1000) and rgb8 (clip/frame/y/x/channel row-major).
At most 128 2x2 RGB patches total. Use genuinely disjoint clips for
training and held evaluation. Numeric coordinates are not natural
language conditioning or semantic prompt understanding.

The 2x2 patch is normalized to [-1,1], packed as 12 RGB values, and
mapped via an encoder MLP 12 -> hidden -> latent, then a decoder MLP
latent -> hidden -> 12. Hidden softsign x/(1+abs(x)), linear output.
Latent width 2..8. Explicit reverse-mode gradients for both halves.
Objective: mean RGB squared error plus temporal weight times mean
squared error of consecutive-frame RGB differences (same spatial
patch within a clip only). No cross-clip temporal pairs. Full-batch
gradient descent with bounded backtracking accepts only nonincreasing
training loss; not Adam or a guarantee of generalization. Continuous
latent values are not an entropy-coded compressed file.

The codec is frozen before prior training. The velocity MLP input
is noisy latent, interpolation time, two numeric condition coordinates,
normalized x/y/frame coordinates. Target is data latent minus noise
under a straight interpolation from uniform [-1,1] noise to data.
The deterministic Park-Miller generator supplies both noise and time.
Fixed bank, bounded repeats. At inference integrate from 0 to 1 using
Euler or Heun and decode. Pointwise patches have independent noise and
no learned cross-patch or cross-frame interaction; temporal coordinates
alone do not establish consistency.

Copy examples/creator/latent-training-policy.json and run:

    nex run tools/creator_latent_flow_train.nex 0
    nex run tools/creator_latent_flow_eval.nex 0 9182
    nex run tools/creator_latent_flow_generate.nex 0 123 2 4 4 0 0 4 1

Generate args: mode, seed, frames, width, height, cond0/cond1 q1000,
steps, sampler (0 Euler, 1 Heun). Only latent-flow.json and arguments
needed for generation. Output latent-frame-0.png etc and
latent-sample.json. For still image use frames=1. Train writes
latent-flow.json and loss history. Held evaluation measures codec
RGB reconstruction and true change MSE, plus velocity MSE on a separate
noise bank. Compare initial/trained prior with the SAME trained codec:
latent coordinates can differ across codecs. None of these measures
alone establishes photorealistic generation quality.

## Joint video flow

For a fixed clip length, concatenate every frame's latent vector at a
given spatial patch into one joint flow state, dimensions frames*latent.
The velocity MLP predicts all frames together using the entire joint
state, time and four condition/spatial coordinates. This adds learned
cross-frame interaction, but not cross-patch interaction or arbitrary
clip-length extrapolation. Train a separate prior over the exact frozen
codec; checkpoint duplicates encoder and decoder to be self-contained.

    nex run tools/creator_latent_joint_train.nex 0 73 16 48 500 3
    nex run tools/creator_latent_joint_eval.nex 0 9182
    nex run tools/creator_latent_joint_generate.nex 0 123 4 4 0 0 4 1

Joint train args mode, seed, prior hidden, steps, learning rate q1000,
noise repeats. Joint generate args mode, seed, width, height, cond0,
cond1, steps, sampler; frame count comes from checkpoint. Both point
and joint samplers use the same frame-major initial noise for paired
comparisons; training bank ordering can differ. Joint output names
joint-latent-frame-*.png and joint-latent-sample.json. Checkpoint
joint-latent-flow.json. Mode -1 performs preflight without writing
(for training, this computes the full fit). Output sets are not atomic,
and the caller should use a fresh output directory to avoid old frames.

## Validation

    sh build.sh
    python3 -Bu tests/neural_latent_flow_check.py /absolute/path/to/nex
    python3 -Bu tests/neural_latent_joint_check.py /absolute/path/to/nex

Both accept --route run or interpret. The first checks sampled
analytic gradients against independent central finite differences,
nonincreasing training losses, held RGB and velocity improvement,
frozen codec comparison, no training/held files during generation,
seed and condition dependence, still/video output and invalid
checkpoint refusal. The second checks separate joint training on
the exact same codec, held velocity, independent sampler reference,
and matched-seed comparisons of generated RGB and temporal change
SSE on two held conditions and three seeds. It does NOT require or
claim that joint generation wins. All tests require route parity.
RGB oracle within one byte for this new contract.

Separate JS arithmetic prototype for the pointwise design (not an
executed NEX program): training codec objective .09125187 -> .07275147,
velocity .49793356 -> .15070632, held RGB MSE .02826956 -> .01362630,
held velocity MSE .55412615 -> .18260527 on the same codec, held
change MSE .00453194 -> .00450458. Sampled finite difference max
absolute error ~3.44e-11. These are tiny synthetic fixtures. No
independent NEX runtime, accelerator, physical M4, perceptual quality,
text alignment, benchmark video or joint-training results yet.

## Scaling direction

First establish independent exact runtime results and measure
joint versus pointwise generation, not just training loss.
Then add spatial-token mixing and temporal attention, larger
latent grids, a learned text/condition adapter, streaming
tiled gradients and a compatible pretrained-weight path.
Use licensed training datasets and disjoint realistic evaluations;
compare prompt adherence, spatial quality, identity and motion,
temporal artifacts, speed and memory under a controlled budget.
Exceeding existing commercial systems is a research objective,
not a demonstrated capability. Keep all paths opt-in until
evidence justifies integration. No default/main/golden or existing
tolerance changes.
