# Factorized Transformer request-local inference cache (experimental)

This opt-in path changes execution/storage, not the #122 weights,
architecture, or output mathematics. It is not a new trained model.
The uncached sampler remains available as the reference.

## Execution

For every block's text cross-attention sublayer, project contextual
text K and V once per request for every independent head. Use the flat
weight offsets directly (no copied complete cross-head weight arrays).
For each velocity evaluation, recompute visual queries, scores,
softmax and output projection with the same active key order and
arithmetic as #122. Each head and layer retains its distinct K/V.
Cache ownership is private to one sample with fixed context and
checkpoint. No global cache, no sharing across prompts or weights.

Spatial and temporal attention and FFN remain unchanged. The
inference-only stack retains the current hidden state rather than a
list of all sublayer states for reverse-mode differentiation. No
training tape is needed for generation. No change to train/backward
paths or existing checkpoint shape. Cache is not created at gain zero.
Both Euler and Heun integrators reuse it for the whole sample.

Use the same factorized-flow.json and frozen CLIP inputs as #122:

    nex run tools/creator_factorized_cached_generate.nex 0 123 2 4 4 2 1 1000

Args mode (-1 preflight, 0 write), seed, frames, width, height,
steps, sampler (0 Euler, 1 Heun), gain q1000.
Outputs cached-factorized-frame-*.png, cached-factorized-sample.json,
cached-factorized-generation.json. The original tool remains a
reference; no change to its filenames. Use fresh output directories;
multi-file writes are not atomic.

## Logical accounting

For positive gain, let L=layers, H=heads, M=text tokens, A=head width,
E=text width, N=visual tokens, D=hidden width and C=velocity calls
(steps for Euler, twice steps for Heun). The report's account array is:

- C, velocity calls
- 2*L*H*M*A, cached K/V scalar elements
- 2*L*H*M*A*E*C, uncached text K/V dot-product terms
- 2*L*H*M*A*E, cached text K/V dot-product terms
- 2*L*H*M*A*E*(C-1), avoided projection terms
- 5*L*N*D, logical hidden state slots referenced by training tape
- N*D, current hidden state elements in inference

The last two quantities are not actual allocator measurements:
block boundaries can refer to the same array and intermediate
working buffers coexist. They exclude model weights, encoder
execution, self-attention, FFN, visual projections, decoder,
runtime overhead and all other working memory. Counts are NOT
peak RSS, FLOPs of the full model, or measured speedup.
At gain zero the projection/state counts are zero (stack bypass).
A one-call request has no projection arithmetic savings, though the
training tape is still omitted.

Example: 2 layers, 2 heads, 77 text tokens, 8-wide head, 768 context
width and 16 Heun steps, 32 velocity calls. Cache 4928 scalar K/V
values; uncached projection terms 121110528, cached 3784704,
avoided 117325824 (96.875% of this specific projection work).
This is an arithmetic example within allowed shapes, not a measured
runtime or visual quality claim.

## Audit

    python3 -Bu tests/neural_factorized_cached_kernel_check.py /absolute/path/to/nex
    python3 -Bu tests/neural_factorized_cached_sample_check.py /absolute/path/to/nex

The first requires exact cached/uncached forward equality under
changed latent state/time with one/two layers, one/two heads and
768-wide text features, and independent scalar reference checks.
The second requires exact latent JSON and PNG bytes across cached
and uncached tools, Euler/Heun, still/clip, different prompt lengths
and order, neutral identity, immutable weights, no training data,
preflight and unsupported prompt refusal. Both accept --route.
Optional neural_generation_suite.py --parents now covers 20 suites.

Actual NEX runtime verification and measured time/RSS comparisons
are pending. #121 has independently passed focused Linux checks,
but its learned context branch worsened RGB confirmation relative
to neutral, so this work does not promote it or claim quality.
#122 audit pending. Keep all paths opt-in. No main/default, existing
goldens or numerical tolerance changes.
