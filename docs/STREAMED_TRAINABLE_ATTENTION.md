# Streamed trainable residual attention (experimental)

Exact scalar attention with row-local probabilities and recomputation
in reverse mode, compatible with the #116 checkpoint and five masks.
This is not a GPU kernel, FlashAttention implementation or new
perceptual model. It changes the storage/traversal of attention, not
its learned objective or the frozen codec/prior.

## Algorithm

For a query i, enumerate only allowed keys in ascending order:
self one key, uniform/global all keys, spatial contiguous keys in
the same frame, temporal strided keys at the same spatial position.
Use a reusable probability row, subtract its maximum before
exponentiation, normalize, and aggregate V. Q/K/V and context are
retained but no N*N probability matrix is retained. Backward
recomputes each row; uses the softmax derivative
ds_j=p_j*(dp_j-sum_k(p_k*dp_k))/sqrt(a), accumulating dQ,dK,dV
and the same projection/parameter gradients as dense #116.
Uniform/self keep Q/K gradients zero by definition.
The arithmetic order is the original key order for active keys;
allow only tiny numerical differences from dense oracles.
No approximate attention, hidden changes to the trained weights,
or removal of valid keys. Global compute remains quadratic.

nrs_account reports six logical scalar counts:
[dense probability elements N*N, streamed forward row elements K,
streamed backward row scratch elements 2*K, retained Q/K/V/context
and output elements 4*N*a+N*z, active pair visits N*K,
dense loop pair visits N*N]. K is mask-specific key count.
These are component allocation/work counts, NOT total live
memory, peak RSS, native allocations, runtime, or speedup. In the
256-token temporal example (64 tokens per frame, 4 frames),
the probability matrix 65536 elements is replaced by a row
of 4; backward needs 8 row scratch elements. For global attention
the row is 256 elements; total memory includes projections,
gradients, input arrays, runtime overhead and checkpoint.
Measure actual RSS and wall time separately; recomputation may
increase compute for global attention.

## Usage

Same checkpoint schema as #116. Use residual-attention.json as
parent and larger clips in latent-training.json / latent-heldout.json.
The streamed layout allows even width/height 2..16, frames 1..4,
up to 256 tokens per clip and 512 tokens across a dataset. The
base codec remains unchanged and conditions are numeric. Increasing
resolution does not imply useful extrapolation or increased quality.

    nex run tools/creator_stream_attention_train.nex 0 211 2 500 1
    nex run tools/creator_stream_attention_eval.nex 0 9182
    nex run tools/creator_stream_attention_generate.nex 0 123 4 16 16 500 -500 1 1 1000

Train args mode, seed, steps 0..32, rate q1000 1..2000, repeats 1..4;
eval mode, seed; generation mode, seed, frames, width, height,
two condition coordinates q1000, steps 1..32, sampler 0 Euler/1 Heun,
gain q1000. Mode -1 computes without writing. Output stream-attention.json
and training report, held report, stream-frame-*.png and stream-sample.json.
Train only residual attention parameters with frozen codec/prior,
same flow-matching objective and bounded backtracking as prior path.
Existing dense and detail-aware Heun training paths are unchanged.
The streamed kernel has not yet been integrated into trajectory adjoints.

A kernel diagnostic reads stream-attention-kernel.json (schema
nex-stream-attention-kernel/1, tokens, features, attention, latent,
per_frame, mode, weights, x, dy). Output y, dx, grad and account.
No file output from diagnostic.

## Verification

    python3 -Bu tests/neural_stream_attention_kernel_check.py /absolute/path/to/nex
    python3 -Bu tests/neural_stream_attention_video_check.py /absolute/path/to/nex

Both accept --route run or interpret. First compares all five small
masks to dense NEX and independent Python finite differences,
plus 128-token global and 256-token spatial/temporal sampled
derivatives. Second trains at 72 tokens (beyond dense cap), verifies
held velocity and frozen parent, compares same weights at small
layout, and checks 256-token generation/replay vs dense Python.
The 16x16 generation is a correctness stress, not visual-quality
evidence. Optional neural_generation_suite.py --parents covers
ten suites, no default registry change.

Local independent PyTorch float64 arithmetic only, NOT NEX:
five small masks plus 128/256-token cases, row recomputation
vs dense autograd maximum absolute output difference 1.39e-17,
input gradient 5.55e-17, weight gradient 8.05e-16.
No NEX runtime, actual memory/time, native or physical M4 evidence
yet. No main/default/golden or existing tolerance changes.
