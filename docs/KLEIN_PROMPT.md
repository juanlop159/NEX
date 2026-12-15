# Klein natural-language image route (research)

NEX is intended to run on authorized assistant-hosted compute. The
client device does not execute inference. This branch adds an explicit
prompt-to-PNG reference launcher over the audited synthetic Qwen,
Klein and VAE pipeline from #135. It is not a deployed service, a
verified pretrained image, or a quality/speed claim.

## Native input generation

The NEX implementation builds four-axis IDs in text-first order:
text (0,0,0,token_index), image (0,row,column,0), following the
publisher's no-reference sampling layout. Initial Gaussian noise
uses NEX's existing Park-Miller/Box-Muller generator with a named
channel-major draw order, transposed into pixel-major packed tiles.
This avoids a large decimal JSON latent input. It is reproducible
within the tested execution contract, NOT PyTorch RNG parity.
The four-step schedule, context encoder, transformer and VAE remain
NEX code. Full numerical RGB trace is opt-in; normal invocation
prints only start/end markers and writes a PNG.

## Tokenizer and asset provenance

Temporary host bridge: use already installed, approved Transformers
and Tokenizers packages, no neural execution in those packages.
The official FLUX.2 Qwen embedder applies the Qwen3 chat template to
a single user message with generation prompt enabled and thinking
disabled; the adapter checks a right-padded 512-token result.
Overlong prompts are explicitly refused, not silently truncated.
Unicode is preserved in the prompt. Literal special tokens, custom
remote code and unapproved file paths are refused.

Reference:
https://github.com/black-forest-labs/flux2/blob/main/src/flux2/text_encoder.py
https://github.com/black-forest-labs/flux2/blob/main/src/flux2/sampling.py
https://huggingface.co/Qwen/Qwen3-4B-FP8
https://huggingface.co/Qwen/Qwen3-4B

Operator provides a trusted tokenizer directory containing ordinary
regular files (copy verified cache symlinks into an approved directory)
and a manifest with schema nex-qwen-tokenizer-assets/1, publisher
Qwen/Qwen3-4B-FP8, explicit 40-hex revision, files (name -> SHA-256),
transformers_version and tokenizers_version. Required files:
tokenizer.json, tokenizer_config.json and config.json. Allowed
additional files: chat_template.jinja, special_tokens_map.json,
added_tokens.json, vocab.json, merges.txt. Include all relevant files
from the same approved revision. No model download or package install.
The adapter copies only verified bytes to a private temporary directory,
sets offline flags and local_files_only, disables remote code, and
requires exact package versions. These are safeguards, not a security
sandbox. Use trusted assets/packages and network-isolated execution.

The inference model intentionally remains the separate BF16 Qwen3-4B
reference, not the FP8 publisher inference path. Use a separate
nex-qwen-bf16-assets/1 manifest with publisher Qwen/Qwen3-4B,
revision (40 hex) and files (three exact shard names -> {bytes,sha256}).
Names: model-00001-of-00003.safetensors through
model-00003-of-00003.safetensors. These hashes are operator-supplied;
the tool does not independently discover or authenticate revisions.
Review publisher license and provenance, including tokenizer, before
use. Klein/VAE checks use existing pinned audits. No hashes are
invented, nor does CI download any weights.

## Prompt request and execution

Example: examples/creator/klein-rain.json. Schema nex-klein-prompt/1,
prompt, width, height, seed, budget {wall_seconds,max_png_bytes}.
The research range is 64..512 per side in multiples of 16. This is an
explicit current implementation cap, not a client hardware limit.
Seed 1..2147483646; four steps fixed for distilled Klein. Budget
limits child wall time (1..3600 seconds) and PNG bytes. Model hashing
and tokenizer preparation are outside the child wall budget; operator
must provision separate storage, memory, cost and total time quotas.
No automatic downscaling, alternate model or remote fallback.

Prepare (no inference, no weights required):

    python3 -B tools/klein_prompt.py prepare examples/creator/klein-rain.json --tokenizer /approved/tokenizer --tokenizer-manifest /approved/tokenizer-manifest.json --out /private/job

This produces immutable request, token record, NEX job and plan with
canonical digests. Verify the plan. The trusted inference asset folder
must contain the three BF16 Qwen shards, the original Klein transformer
named klein-transformer.safetensors and the verified VAE decoder subset
named flux2-decoder.safetensors. Prepare the subset separately using
tools/flux2_vae_assets.py extract and retain the publisher VAE source.

    python3 -B tools/klein_prompt.py render --out /private/job --nex /approved/nex --weights /approved/weights --qwen-manifest /approved/qwen-manifest.json --vae-source /approved/vae-original.safetensors --backend 0 --allow-render

Backend 0 is the scalar reference; 1 requires the existing opt-in
Vision-compatible host, not a GPU entitlement. Rendering checks pinned
assets and exact runtime/source identities, runs one bounded supervised
child, and validates PNG dimensions, raster and digest before publication.
Each attempt retains bounded diagnostics. No background process, queue,
or checkpoint resume across calls on this modern path yet; timeout
returns an interrupted state and preserves the failed attempt. A partial
publication requires manual investigation and a fresh job. Successful
jobs cannot be overwritten. Use trusted immutable model files and a
private, non-hostile workspace. Do not expose this as a network service
without deployment-level isolation, authentication and quotas.

    python3 -B tools/klein_prompt.py status --out /private/job

When complete, the assistant can deliver image.png and result.json
through its authorized artifact transport. Status checks byte integrity
and the recorded plan/run identities; it is not a signature or
assessment of visual quality. The client need not install NEX.

## Tests and evidence

    python3 -B tests/klein_prompt_plan_check.py
    python3 -B tests/klein_prompt_launcher_check.py
    python3 -B tests/klein_seeded_check.py
    python3 -B tests/klein_seeded_check.py /absolute/nex
    python3 -B tests/klein_seeded_check.py /absolute/nex-vision --vision

Author copied exact Git blobs and verified git hash-object:
030e7307e798b965ff77a1acc7e0b9c2273710a1 (tokenizer adapter),
ae9436cbb7c45e7adda247cbf1bbbe7660decd7d (plan),
d7e2184bc2d4efc11e3801d3f925cca7f4b73852 (test).
The first test passed locally using a fixture tokenizer: Unicode,
padding, overlength refusal, pinned staging and strict job planning.
Transformers/Tokenizers are not installed in author sandbox; no
official tokenizer assets loaded. Clone failed DNS. Full launcher,
native noise and composed synthetic runtime checks remain pending
independent audit at the exact SHA.

Next: compare real Qwen tokenizer IDs against the publisher on several
languages, audit real VAE and Qwen/Klein assets, compare intermediate
states to the official implementations, then generate and assess an
actual recognizable image with the rain request. Resolve precision,
performance, native tokenizer migration, modern checkpoint resume and
accelerator work before claiming usable frontier image quality.
