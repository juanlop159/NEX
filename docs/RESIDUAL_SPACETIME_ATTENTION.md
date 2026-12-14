# Residual spatiotemporal attention and decoded-rollout training (experimental)

This branch follows #115's verified negative joint-cuboid result.
The original pointwise latent-flow codec and prior are immutable.
The new attention block is an additive velocity correction, not a
replacement. It is a trainable attention reference, not a complete
diffusion transformer or a pretrained text-to-video model.

## Matched attention modes

For each clip, collect frame-major 2x2 latent patches. Each token
has latent state, common flow time, two numeric conditions and
normalized x/y/frame coordinates (d=latent+6). Learn Q,K,V
linear projections to a shared attention width and an output
projection back to latent width. Stable masked softmax per row;
scores QK^T/sqrt(width). Zero output initialization gives exact
base velocity. Train all Q/K/V/O weights with explicit derivatives
through projection, masked softmax and context aggregation. No
automatic differentiation runtime or external ML dependencies.

Modes use identical parameter layout, base, seed and coherent
noise-time bank:

1. self-only (no token interaction)
2. uniform global (fixed equal weights)
3. learned global (all spatial and temporal tokens)
4. learned spatial (same frame)
5. learned temporal (same spatial patch)

Modes 1/2 have exactly zero Q/K gradients. This explicitly tests
whether learned attention is more useful than simple averaging.
There is no claim that a lower velocity loss is a quality win.
This is single-head, no normalization/feedforward Transformer
stack, no semantic text encoder. Full n*n probabilities are
stored for the bounded reference (n<=64); not a FlashAttention
or production streaming implementation. Joint generation is
bidirectional over a fixed clip, not causal continuation.

Use the #115 latent-flow.json and latent-training.json:

    nex run tools/creator_residual_attention_train.nex 0 73 4 3 16 500 2
    nex run tools/creator_residual_attention_eval.nex 0 9182
    nex run tools/creator_residual_attention_generate.nex 0 123 2 4 4 0 0 4 1 1000

Train args mode (-1 preflight, 0 writes), seed, attention width
2..16, mask mode, updates 0..128, rate q1000 1..2000, repeats 1..4.
Train writes residual-attention.json (includes exact frozen base)
and loss report. Eval reads latent-heldout.json with separate
noise and reports base/corrected velocity MSE on identical states.
Generate args mode, seed, frames, width, height, cond0/cond1,
integration steps, sampler, gain q1000. Gain zero is exact prior
parity; output PNGs and latent state require only the checkpoint
and args. Heun/Euler supported. No training/held files read.
Use a fresh output directory to avoid stale frames. Multi-file
writes are not atomic. Preflight computes the operation.

## Conservative offline calibration

    nex run tools/creator_residual_attention_calibrate.nex 0 123 124 4 1
    nex run tools/creator_residual_attention_score.nex 0 311 312 4 1 0

Calibration reads latent-calibration.json, tests five gains
0/250/500/750/1000, compares identical initial noise and condition
to the frozen prior. Reject gain if RGB8 SSE OR truth-relative
consecutive-frame RGB change SSE increases on ANY calibration
clip/seed pair. Among passing trials choose strictly lower sum
of both SSEs, tie goes to smaller gain, default zero. This is
a deliberately conservative finite-sample gate, not a proof
of generalization. It never changes the weights or generation
policy. Confirmation reads separate latent-confirmation.json
and explicit selected gain (last CLI arg), separate seeds.
Report paired scores and guard result, without reselecting.
Both tools use target clips only for offline scoring, not as
inputs to generation. Caller must enforce disjoint provenance,
conditions and representative scenes. Numeric conditions are
not natural-language prompts.

## Train through actual decoded generation

Velocity regression may not optimize the final RGB output.
The second path runs a full Euler trajectory (1..8 steps) and
computes continuous decoded RGB MSE plus weighted MSE of actual
consecutive-frame RGB differences. No clipping or quantization
during training. Backpropagate from the frozen decoder through
every integration step, including the frozen base prior's
input Jacobian; only attention weights update. Cache latent
states and recompute activations during reverse pass. This
reduces saved activations but does not make the scalar VM fast.
Noise bank is fixed, separate seeds for held/confirmation.
Do not assume the deterministic target loss preserves sample
diversity or transfers to larger datasets.

    nex run tools/creator_attention_rollout_train.nex 0 211 2 1000 4 500 1
    nex run tools/creator_attention_rollout_scaled_train.nex 0 211 2 1000 4 50 1
    nex run tools/creator_attention_rollout_eval.nex 0 9182 2 1000

Args mode, seed, Euler steps, temporal weight q1000, updates
0..32, rate q1000, repeats 1..2. Raw gradient descent with bounded
backtracking; optional scaled direction g/max(max(abs(g)),1e-12)
limits max-coordinate step to the chosen rate (<=.1), also uses
backtracking on the same training objective. Scaled is not Adam.
Writes separate rollout-attention.json and scaled-rollout-attention.json
with loss reports; no automatic checkpoint promotion. Held eval
compares raw rollout against residual-attention.json on identical
noise, checking exact frozen-base equality. To sample another
checkpoint copy it as residual-attention.json in a separate working
directory; use Euler steps matching training for direct comparison.
Quantized generation quality remains a separate score.

## Independent evidence and tests

    sh build.sh
    python3 -Bu tests/neural_residual_attention_grad_check.py /absolute/path/to/nex
    python3 -Bu tests/neural_residual_attention_check.py /absolute/path/to/nex
    python3 -Bu tests/neural_residual_attention_quality_check.py /absolute/path/to/nex
    python3 -Bu tests/neural_attention_rollout_check.py /absolute/path/to/nex

Each accepts --route run or interpret. Opt-in runner:

    python3 -Bu tests/neural_generation_suite.py /absolute/path/to/nex --parents --report /tmp/nex-neural-audit.json

Runs six suites including #115, reports exact source/binary/log
hashes, wall time and exits. Stops at first failure. No default
IMAGE/CI registration or previous tolerance/golden changes.

Independent JS arithmetic experiment (not NEX execution):
170 weight/input finite differences over five masks, max absolute
error 2.98e-12. Common coherent held velocity MSE .24155985.
After 16 updates: self .23488203, uniform .23969780, learned global
.23966374, spatial .24202769, temporal .23752613. Learned global
barely improves over uniform; spatial is worse than base.
Two generated 4x4 clips, same paired seeds/conditions: base RGB/change
SSE totals 58800/34328; self 58944/34634; uniform 58696/34074;
global 58737/34341; spatial 59778/36138; temporal 58863/33701.
No uniformly superior mode. Do not promote on velocity loss alone.

Separate local PyTorch float64 autograd reference (not executed
NEX code) using the layered moving-object fixture and two Euler
steps, sampled full-trajectory finite difference error 1.63e-12.
Four raw updates training objective .137827875 -> .137823852,
held .080836315 -> .080835686, four quantized confirmation pairs
unchanged. Four scaled updates training .137184677, held .080689773.
Confirmation RGB/change SSE (before vs scaled):
145218/111130 -> 145293/111196 (worse);
137131/107256 -> 136611/107159;
98661/44412 -> 97596/44251;
105607/58253 -> 104779/57835.
Three pairs improve, one worsens; strict guard would reject
automatic promotion based on these particular confirmation pairs.
These are tiny synthetic clips with calibrated numeric conditioning,
not perceptual quality, commercial comparisons or NEX runtime
results. Actual focused NEX, native, full CI and physical M4
verification pending. Maintain all new paths opt-in.

Next research: spatial/temporal multi-head residual blocks,
learned text adapter with compatible pretrained weights, richer
real licensed training and test data, efficient tiled attention
and gradient computation, motion/identity/semantic evaluation
at meaningful resolution. No evidence of surpassing Seedance,
Nano Banana, GPT Images or Higgsfield at present.
