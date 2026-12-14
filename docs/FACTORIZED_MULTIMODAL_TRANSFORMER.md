# Factorized multimodal Transformer residual (experimental)

A new opt-in architecture trained directly on paired captions and RGB
clips. The existing #121 single cross-attention path is preserved as a
separate comparator. The visual codec, visual prior and CLIP encoder
remain frozen. This is a small scalar research implementation, not a
production model or a demonstrated frontier-quality generator.

## Block and parameter layout

Config [visual feature width, context width, latent width, hidden
width, head width, heads, layers, FFN width]. Visual feature width is
latent+6 and the legacy two numeric condition coordinates are zero.
The flat checkpoint layout is an input projection D->H, L independent
blocks, and a zero-initialized readout H->Z. Each block has four
pre-normalized residual sublayers in the following order:

1. Spatial self attention (same frame, all positions).
2. Temporal self attention (same spatial position, all frames).
3. Cross attention to all retained contextual text tokens.
4. Position-wise nonlinear FFN (softsign hidden activation).

Every attention sublayer has independent Q/K/V/output projections for
each head. Head outputs are projected into the common hidden width
and averaged; this is mathematically a concatenation/output projection
with a fixed 1/heads multiplier, not shared head weights. Spatial and
temporal masks are factorized; sequential composition mixes both axes
without a full space-time probability matrix. Cross attention uses
the existing #121 rectangular row recomputation. The stack itself
does not yet reuse text K/V across sampler evaluations.

Each sublayer has independent adaptive RMS normalization:
u=x/sqrt(mean(x*x)+1e-5), y=(1+g+t*s)*u+b, where g,s,b are
trainable per-channel vectors and t is flow time. At init g,s,b=0.
The analytic derivative includes the RMS denominator:
dx_j = r*dy_j*scale_j - x_j*r^3*sum_i(dy_i*scale_i*x_i)/H.
Time is held fixed as a schedule input for the normalizer derivative;
the separate visual time feature participates normally in dx.
Residual backward adds the identity path. Independent head-local
gradient arrays are accumulated in their own flat offsets, no tying.
Forward saves sublayer hidden states and recomputes projections and
softmax rows on backward. FFN input/weight gradients reuse the
existing explicit MLP derivative. Zero readout initializes exact
neutral base and delays non-readout gradients until the readout moves.
This design does not claim state-of-the-art normalization or attention.

Bounded initial contract: H=2..8, head width=2..8, heads=1..4,
layers=1..3, FFN width=2..32, latent width=2..8, text width=1..1024,
visual tokens=1..256, text positions=3..77 for CLIP inputs.
No new GPU kernel or high-resolution quality evidence.

## Train, generate and evaluate

Use existing token-training.json and separate token-heldout.json and
token-confirmation.json from #121, same encoder metadata, and
stream-attention.json frozen visual parent.

    nex run tools/creator_factorized_train.nex 0 73 2 2 2 2 3 2 50 1
    nex run tools/creator_factorized_eval.nex 0 1 9182
    nex run tools/creator_factorized_eval.nex 0 2 311
    nex run tools/creator_factorized_score.nex 0 1 1 123 124

Train arguments mode (-1 no write/0 write), seed, H, head width, heads,
layers, FFN width, updates (0..32), rate q1000 (1..2000), repeats
(1..4). Full-batch flow matching with a common fixed noise/time bank,
strictly decreasing accepted updates and bounded backtracking. All
stack parameters train; no parent or CLIP weight updates. Output
factorized-flow.json embeds the immutable visual base plus encoder
metadata, config and weights. factorized-training.json reports losses
and accepted rates (0 for refusal). No held split read during training.

Eval mode, split 1/2, seed. Report [neutral, matched, cyclically
swapped] velocity MSE. Score mode, steps, sampler 0 Euler/1 Heun,
two distinct seeds; per clip/seed five RGB8 metrics for neutral,
matched and swapped. Distinct swapped context count is explicit.

For prompt generation use caption-prompt.txt and the existing
compatible frozen CLIP encoder/tokenizer files:

    nex run tools/creator_factorized_generate.nex 0 123 2 4 4 1 1 1000

Args mode, seed, frames, width, height, steps, sampler, gain q1000.
Output factorized-frame-*.png, factorized-sample.json and
factorized-generation.json. No separate visual parent or training/
evaluation data required. Gain zero bypasses stack exactly. Positive
gain up to 4 is residual scaling, not trained classifier-free guidance.
Fresh output directory recommended; outputs not atomic.

Train the #121 single model on the same parent/data/noise/update
budget separately, then compare:

    nex run tools/creator_token_cross_train.nex 0 73 2 1 2 50 1
    nex run tools/creator_factorized_compare.nex 0 311 1 1 123 124

Comparison verifies identical parent and encoder metadata, and exact
neutral metrics. Report velocity [neutral, single matched, single
swapped, stack matched, stack swapped, single uniform ablation],
parameter counts [single,stack], and per clip/seed RGB8 rows:
[clip,seed, neutral five, single matched five, single swapped five,
stack matched five, stack swapped five]. Metrics are RGB, spatial,
temporal, seam and interior MSE. Same data, noise and updates is
not equal FLOPs or equal parameter count. Do not interpret a
synthetic comparison as perceptual quality or model superiority.

## Tests and evidence

    python3 -Bu tests/neural_factorized_kernel_check.py /absolute/path/to/nex
    python3 -Bu tests/neural_factorized_flow_check.py /absolute/path/to/nex

The independent scalar oracle verifies 1/2-layer and 1/2-head cases,
all small and sampled deep parameter derivatives, visual input
derivatives at fixed schedule time, zero readout, malformed inputs,
two-layer/two-head paired training, matched single model comparison,
held counterfactuals, deterministic neutral identity and generation
without training data. Both accept --route run or interpret.
Optional neural_generation_suite.py --parents now 18 suites.

Actual local NumPy manual forward/backward versus independent PyTorch
autograd (float64, random nonzero parameters, 6 visual tokens, 4 text
tokens, 2 heads, 2 layers, 472 trainable parameters):
output max abs difference 4.16334e-17, parameter derivative
2.77556e-16, visual input derivative 3.33067e-16. This is a mathematical
verification on a random small case, NOT a NEX runtime test or
training result. Actual NEX execution, native VM, M4, full CI,
semantic alignment on real pretrained weights, quality and performance
remain pending. No main/default, existing goldens or tolerances changed.
