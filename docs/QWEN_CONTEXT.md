# Qwen3 BF16 text context for modern image generation (research)

NEX now has a candidate prepared-token context encoder and a direct
in-memory handoff to the existing Klein flow transformer. This is not
yet prompt-to-image, real-weight parity, GPU acceleration or image quality.

## Scope and publisher provenance

The original FLUX.2 code uses three intermediate hidden-state taps
(9,18,27) of a Qwen3 encoder at a fixed context length of 512 tokens.
Its current reference loader chooses Qwen3-4B-FP8 for Klein 4B.
This branch deliberately targets the separately published BF16
Qwen/Qwen3-4B as an initial numerical reference. FP8 packed formats,
scale handling and parity are NOT supported by this reader.

Sources:
https://github.com/black-forest-labs/flux2/blob/main/src/flux2/text_encoder.py
https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json
https://huggingface.co/Qwen/Qwen3-4B/blob/main/model.safetensors.index.json
https://huggingface.co/Qwen/Qwen3-4B-FP8/blob/main/config.json

The BF16 config has vocabulary 151936, model width 2560, 32 query
heads, 8 key/value heads, head dimension 128, FF width 9728, 36 layers,
RMS epsilon 1e-6 and rotary theta 1e6. Query width 4096 is different
from the residual width 2560. The context takes the post-block
states after 9,18,27 layers, before final normalization, and concatenates
them per token to width 7680. Only the first 27 layers are needed;
no LM head, sampling of text or autoregressive cache is used.

## Architecture

- Validate required publisher-named tensors and their exact shapes/dtype
  across up to eight already validated immutable shard indexes. Resolve
  a unique source for each tensor; reject missing, duplicate or F16
  required descriptors. No model-sized weight copy.
- Read selected embedding rows and matrix panels from disk.
- Use split-half rotary Q/K (distinct from FLUX's adjacent-pair convention),
  per-head Q/K RMSNorm, grouped-query attention with shared K/V, a
  causal mask with explicit right-padding boundary, and bounded query
  windows. Padded queries retain states but never attend to padding keys.
- Use input/post-attention RMSNorm, residuals and separate SwiGLU gate/up/down
  projections. Process FF windows and output projections without building
  the full large FF activation.
- Retain three tapped states and concatenate in token tiles. At publisher
  geometry the context contains 3,932,160 values (30 MiB of FP64 logical
  payload); this is not total peak memory.
- Hand the tiles directly to Klein, retile if needed, and run one shifted
  Euler denoising step. No context-wide decimal JSON round trip or flat
  array. The current diagnostic recomputes context for each invocation;
  durable context caching/checkpoint transport remains future work.

The optional host accelerates supported projection primitives. Masked
attention is currently NEX scalar reference. No performance claims.

## Diagnostic usage

Trusted operator supplies a reviewed immutable checkpoint on an authorized
executor, not on the end user's device. No automatic downloads. For mode 1,
use the three original BF16 shard filenames model-00001-of-00003.safetensors
through model-00003-of-00003.safetensors in a private working directory.
Independently verify publisher file identities, license and tokenizer before
execution. This branch validates selected descriptors, not full shard hashes,
publisher index JSON, tokenizer provenance or all unused model layers.

Use qwen-context.json with schema nex-qwen-context/1, geometry
[151936,2560,32,8,128,9728,36], taps [9,18,27], opts
[tile,panel,ff_window,backend_placeholder], ids (512 prepared integer
token IDs), positions (512 explicit nonnegative positions), valid
(number of unpadded prefix keys). Start with conservative tiles such
as 32; limits are executor/model limits, not client-device constraints.

    nex run /absolute/NEX/tools/creator_qwen_context.nex 1 0

The second argument 1 selects the optional existing Vision host;
0 is the scalar reference. Mode 0 uses two small synthetic shards
qwen-0.safetensors, qwen-1.safetensors. The printed context is a diagnostic,
not an efficient production transport. The model uses FP64 reference
arithmetic; exact BF16 activation rounding is not implemented here.
Right-padding and positions are an explicit contract; confirm them
against the official tokenizer/template before claiming parity.

For combined evaluation, qwen-klein.json uses schema
nex-qwen-klein-step/1, with qwen fields as above and klein fields as
in the existing Klein step job (omit context; keep prepared image,
IDs/axes, steps/step, geometry and opts). Text-token count and context
width must match Qwen. The original Klein BF16 transformer is required
in mode 1, alongside the original BF16 Qwen shards.

    nex run /absolute/NEX/tools/creator_qwen_klein_step.nex 1 0

Output is denoised latent tiles, NOT an image. No raw prompt tokenizer,
reference-image conditioning, original RNG/latent pack parity or VAE.

## Verification

    python3 -B tests/qwen_context_check.py
    python3 -B tests/qwen_klein_bridge_check.py
    python3 -B tests/qwen_context_check.py /absolute/nex
    python3 -B tests/qwen_klein_bridge_check.py /absolute/nex
    python3 -B tests/qwen_context_check.py /absolute/nex-vision --vision
    python3 -B tests/qwen_klein_bridge_check.py /absolute/nex-vision --vision

The first two are independent reference-only checks. Runtime tests use
small synthetic, sharded BF16 tensors, unequal query/residual width,
GQA, causal prefix invariance, different tile/FF partitions, missing or
duplicate required tensors, dtype refusal, invalid token/tap/padding
boundary, prompt-token sensitivity and exact input-file immutability.
Composed test checks the actual context handoff and one latent update
against the independent dense Qwen + Klein oracles. New fixture tolerance
1e-10; no preexisting golden or tolerance changed.

No real model weights or runtime execution verified by the author in
this session. Promotion requires independent exact-SHA tests, comparison
with actual publisher-prepared inputs and mid-layer activations, tokenizer
and asset provenance, BF16/FP8 distinction, full original Klein inference
and a VAE-decoded actual image. Do not describe any synthetic result as
competitive creative quality.
