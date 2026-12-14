# Full-token cross attention for image/video flow (experimental)

This research path removes the two-scalar text adapter bottleneck of #120.
Every visual latent token can query all contextual text states from the
existing frozen CLIP encoder. It is not yet a production diffusion
transformer, and no pretrained visual/text alignment or frontier quality
is implied. The original visual checkpoint remains frozen.

## Architecture

A prompt is tokenized with the supported ASCII BPE subset, encoded with
the existing original-layout causal CLIP encoder, and truncated only
after the first EOT (inclusive), not by dropping prompt content. Each
hidden row is normalized individually; the start token, all prompt
tokens, and first EOT are retained. No repeated EOT padding enters
attention. Text width 1..1024, sequence length up to 77 (bounded by
declared encoder positions). Unsupported input refuses rather than
silently approximating tokenization. Encoder ID/config/merge count/file
sizes must match; these checks are NOT cryptographic weight hashes.

For visual features X (N x D) and context C (M x E), learn Q=X Wq^T,
K=C Wk^T, V=C Wv^T, H=softmax(Q K^T / sqrt(A)) V, R=H Wo^T.
D=latent+6, A=2..16, output latent 2..8. The prior's two old numeric
coordinates are explicitly zero, so the only text-specific input is
C. Frozen base velocity includes its full existing streamed self
attention. Cross attention adds a learned residual; Wo initially zero.
Mode 0 is uniform attention over the actual M tokens; mode 1 learns
query/key scores. These are separate trainable models with identical
initial weights and noise. Uniform weights do not imply a constant
output across prompts; it still aggregates context values.

Stable row softmax and backward recomputation, no retained N*M matrix.
Both input VJPs and all Q/K/V/O parameter gradients are implemented.
For inference, K,V are projected once for a given prompt and checkpoint,
then reused through every Euler/Heun velocity evaluation. No global
or cross-checkpoint cache. The kernel diagnostic asserts exact equality
of prepared and nonprepared outputs. Cross gain 0 is the exact neutral
visual base, not classifier-free guidance with a trained unconditional
branch. Gains up to 4 are explicit extrapolation, not a quality claim.

The base model is unchanged; cross residual training uses full-batch
rectified flow matching with shared noise/time per clip, frozen encoder
and visual prior, bounded backtracking and strictly decreasing training
loss for accepted steps. It learns directly from paired RGB clips and
text contexts, not two externally assigned numeric labels. This branch
does not yet differentiate whole decoded trajectories through cross
attention. No text encoder fine tuning.

## Data and commands

Prepare compatible caption-encoder.json, caption-encoder.safetensors,
caption-vocab.json and caption-merges.txt as documented in #120. Supply
stream-attention.json from the existing frozen visual route. All inputs
and weights must be appropriately licensed and have known provenance.
The following are tiny schemas, not useful pretrained training data:

    {"schema":"nex-caption-clips/1","clips":1,"frames":1,
     "width":2,"height":2,"captions":["example caption"],
     "rgb8":[0,0,0,0,0,0,255,255,255,255,255,255]}

Use separate token-training-captions.json, token-heldout-captions.json
and token-confirmation-captions.json, with disjoint target provenance
and captions, and >=2 clips for evaluation. Even image dimensions 2..16,
frames 1..4, up to 256 visual tokens per clip and 512 total per split,
clips 1..8. Images are one-frame clips. Explicit encoder metadata and
variable-length context arrays are stored in token-*.json. Direct
feature input must be normalized and length-consistent with the encoder.

    nex run tools/creator_token_context_extract.nex 0 0
    nex run tools/creator_token_cross_train.nex 0 73 3 1 4 500 1
    nex run tools/creator_token_context_extract.nex 0 1
    nex run tools/creator_token_cross_eval.nex 0 1 9182
    nex run tools/creator_token_context_extract.nex 0 2
    nex run tools/creator_token_cross_score.nex 0 2 1 123 124

Extract args mode -1/0, split 0/1/2. Train mode, seed, attention width,
cross mode 0/1, updates 0..32, rate q1000 1..2000, repeats 1..4.
Outputs token-cross-flow.json (self-contained nested frozen visual
parent plus cross weights and text encoder metadata) and
token-cross-training.json. Eval mode, split 1/2, seed; report velocity
MSE [neutral base, matched context, cyclically swapped context,
same weights with uniform attention]. No retuning or automatic selection.
Score mode, steps 1..32, method 0 Euler/1 Heun, two distinct seeds.
Each row [clip,seed, five neutral metrics, five matched metrics,
five swapped metrics] (RGB, spatial difference, temporal difference,
patch seam, within-patch MSE in RGB8 units). Counterfactuals keep
noise, geometry, target and parent fixed, swap entire context sequences.
Report count of distinct swapped contexts; identical encodings can
occur and do not constitute meaningful negative controls. No assumption
that matched wins; report regressions. Evaluation is not a perceptual
or semantic benchmark and must never be used for hidden training.

For generation, provide caption-prompt.txt and the same frozen encoder
files. No paired datasets or separate visual checkpoint are read:

    nex run tools/creator_token_cross_generate.nex 0 123 2 4 4 2 1 1000

Args mode, seed, frames, width, height, steps, sampler, cross gain q1000.
Outputs token-frame-*.png, token-sample.json and token-generation.json
with actual token IDs and gain. Mode -1 runs without writing.
Fresh output directory recommended; multi-file writes are not atomic.

## Verification

    python3 -Bu tests/neural_token_cross_kernel_check.py /absolute/path/to/nex
    python3 -Bu tests/neural_token_cross_flow_check.py /absolute/path/to/nex

Both accept --route run or interpret. Independent scalar oracle checks
rectangular forward, all small input and parameter finite differences,
one-token and uniform cases, 768-wide features, cached output parity.
End-to-end synthetic CLIP fixture tests normalized full context extraction,
nonconstant encoded RGB targets, independently trained uniform and learned
attention controls, held caption swap and confirmation scores, exact
neutral identity, prompt order, replay, metadata/length refusals, and
no labeled data or separate visual checkpoint at inference. It does
not require held loss to improve or assert semantic understanding.
Optional neural_generation_suite.py --parents now has 16 suites.

Separate local PyTorch float64 arithmetic verification (not NEX):
random rectangular cases 4x3, 3x1, 8x5 with 768-wide text, and
256 visual x 77 text tokens with text width 768, head width 8.
Row-local recomputation/manual derivatives versus dense autograd:
max absolute output error 5.274e-16, visual input 4.996e-16,
context input 2.221e-16, parameter gradient 8.882e-15.
This verifies the mathematical reference only, not actual NEX
execution, training convergence, throughput or peak memory. Actual
NEX run/interpret, M4, native VM, full CI, real pretrained weights
and realistic prompt alignment benchmarks pending. No main/default,
existing goldens or numerical tolerances changed.
