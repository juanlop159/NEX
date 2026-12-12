# Context keyframes in the portable NEX Creator (experimental)

The optional positive_context_keys and negative_context_keys fields
describe explicit CLIP token-ID keyframes. Unlike interpolating token
IDs, NEX encodes each distinct context with the original local CLIP
checkpoint, then linearly blends the encoded vectors with exact Q8
coefficients. The motion model, SD1.5 U-Net, DDIM and TAESD are
unchanged. No learned temporal denoiser, semantic motion, or quality
claim. This is separate from Codex's Apple Silicon Vision route.

## Job contract

Use examples/creator/sd15-transition-context-loop.json. Each key is
[frame, token_ids]. The first frame is zero and matches the job's
positive_ids or negative_ids; the final key is frames-1. Two to eight
keys per active branch, 1..77 positions per sequence, IDs in 0..49407,
and fixed position count within each branch. The optional
conditioning_ease is 0 (linear) or 1 (rational cubic smoothstep).
Interpolation parameter is rounded to Q8; exact endpoints and identical
ID lists canonicalize to a single descriptor. The two branches may
have different position counts. Tokens are explicit examples, not
a claimed natural-language prompt. Prompt-file mode cannot be mixed
with context keys; use the existing pinned tokenizer separately to
obtain token IDs. Mode 7 (single token-context inspection) refuses
keyframed jobs; preflight -1 and -2 expose the descriptor schedule.

## Memory and computation

A context bank has at most eight FP64 tensors of 77*768 values
per active branch (3,784,704 logical bytes), plus temporary blend and
encoder allocations. This bound is not peak RSS. In batch mode NEX
encodes each distinct active token sequence once. A cold single-frame
render encodes its descriptor endpoints only. Per-frame U-Net
projections still use the existing cache budget. Cross-frame K/V
retention is explicitly refused with context schedules; no unsafe
reuse of projections from changed text. CFG 0/1 skips the inactive
branch; its changing descriptor does not invalidate an otherwise
matching frame.

Frame reuse requires the same crop, sampled guide strength, and all
active context descriptors. A reversed blend is conservatively distinct.
For the supplied five-frame example, the source ledger [0,1,2,3,0]
requires four evaluations and one reuse. With guidance 7.5 and two
steps, plan 16 U-Net calls, 3 batch CLIP encodes, 10 cold CLIP encodes.
Those are derived invocation counts, not measured timings or new
weighted output. The durable driver binds the original token schedule
to the canonical identity; a changed schedule is refused. The manifest
records descriptor tables, distinct context counts, frame_clip_calls
and sequence_cold_clip_calls.

## Development gates

    python3 tests/sd15_conditioning_path_check.py bin/nex-linux-amd64
    python3 tests/sd15_batch_audit_check.py
    python3 tests/sd15_sequence_resume_check.py bin/nex-linux-amd64

The first includes a no-weight NEX probe with synthetic encoded
vectors, not real CLIP output. Use --probe-only for isolated module
checks. The remaining integrated preflight, durable media, full
conformance, and original-weight paired batch/single RGB checks must
pass in a clean exact checkout before promotion. The matched driver
also accepts --positive-context-keys and --negative-context-keys
(JSON key arrays) and --conditioning-ease; it derives initial IDs
from the first keys. For 77-token natural contexts, use pinned
tokenizer assets and save their provenance separately. Still-image
entrypoints refuse context timeline fields.

No new pretrained inference benchmark or visual quality is established
by the synthetic arithmetic and plan checks.
