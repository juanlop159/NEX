# Modern resumable image execution (research)

The end user's device is a client. Run NEX in an authorized assistant
sandbox or approved worker with provisioned models and resources.
This branch extends the #136 prompt route to bounded, synchronous,
independently committed stages; it is not a deployed service.

## Stages and numerical contract

The original distilled Klein reference has six stages:

| Index | Work | Committed artifact |
| --- | --- | --- |
| 0 | Qwen intermediate context | tensor.f64 (kind 1) |
| 1 | Seeded noise and first Euler interval | tensor.f64 (kind 2, step 1) |
| 2 | Second Euler interval | tensor.f64 (kind 2, step 2) |
| 3 | Third Euler interval | tensor.f64 (kind 2, step 3) |
| 4 | Fourth Euler interval | tensor.f64 (kind 2, step 4) |
| 5 | VAE decode and RGB8 PNG | image.png |

Context is computed once. The native stage entry opens only the model
needed by the current operation; the supervisor still re-audits the
entire asset set to keep a fixed run identity. The final native stage
needs the final latent and VAE but not Qwen, Klein or context.

Stage tensors use 24-byte little-endian header:
eight ASCII bytes NEXF64L1, then four unsigned 32-bit integers
(kind, rows, width, completed step). Payload is row-major IEEE
binary64; no per-tile metadata and no lossy dtype conversion.
The host converts NEX's bounded numerical records into that format;
the native reader decodes each tile by range, validates shape/step,
length, finite magnitude <= 1e100, and avoids a full flattened array.
Numerical zero sign is not part of the native API contract.
Native decimal-to-binary round-trip and staged-vs-uninterrupted PNG
identity are required runtime tests, not claimed solely from the
host codec's bitwise round-trip.

At 512 x 7680 context values, the exact file size is 31,457,304
bytes (30 MiB payload plus 24-byte header). For a 512 x 384 image,
the 768 x 128 latent checkpoint is 786,456 bytes. These are artifact
sizes, not peak RAM/VRAM. The temporary stdout trace can be larger;
the supervisor spools it to disk rather than collecting it in RAM.
Records are limited to 4096 numbers and bounded line length, total
stdout <= 128 MiB with a shape-derived cap, stderr <= 1 MiB.
Private logs retain latent/context data; operators must apply
appropriate access, retention and total disk quotas.

## Execution

Prepare a job exactly as described in docs/KLEIN_PROMPT.md.
For that fresh job, choose the staged route instead of monolithic
render. Do not mix the two publication contracts.

    python3 -B tools/klein_staged.py status --out /private/job
    python3 -B tools/klein_staged.py advance --out /private/job --nex /approved/nex --weights /approved/weights --qwen-manifest /approved/qwen-manifest.json --vae-source /approved/vae-original.safetensors --backend 0 --allow-render

Each advance performs exactly one missing stage; inspect status and
invoke again if authorized and needed. The worker does not start
a daemon, queue, unattended loop or remote service. A completed job
is idempotent. Budget is wall time per child, not a total job deadline;
asset hashing, validation and publication are outside this budget.
A single Qwen or Euler stage may still exceed the host's timeout.
This is not block-level resume or a claim of interactive latency.

The immutable staged-run.json binds runtime binary, transitive
source files, backend, model asset audits and original plan.
Every committed stage directory contains exactly one tensor or PNG
and a canonical receipt with the plan/run SHA-256, prior receipt
SHA-256, index, artifact dimensions, size and SHA-256. Status checks
the complete contiguous prefix; missing/modified artifacts, wrong
receipts, nonfinite data and changed run identity are rejected.

The supervisor writes an isolated attempt with bounded logs,
validates the complete output, rechecks prior artifacts and identity,
then fsyncs and renames a same-filesystem temporary directory into
the committed prefix under the job's advisory lock. Interrupted
or failed attempts do not overwrite the last committed stage.
If killed around rename, inspect and validate the actual durable
prefix before proceeding; no promise of recovery on every filesystem.
Do not delete or rewrite the prefix. No hostile concurrent writers,
untrusted executables, network clients or cross-host resume guarantee.
An interrupted stage recomputes that stage, not earlier committed
ones. The existing monolithic route now refuses a staged job.

When rendered, status returns stage-005/image.png and its receipt.
The authorized assistant delivers the actual artifact through its
supported file transport. The receipt verifies byte integrity, not
a signature, visual quality, or authenticity against a malicious
operator. No automatic model downloads, installations, proprietary
inference API calls or mandatory creative subscription.

## Evidence

    python3 -B tests/klein_stage_codec_check.py --full
    python3 -B tests/klein_staged_launcher_check.py
    python3 -B tests/klein_staged_native_check.py /absolute/nex
    python3 -B tests/klein_staged_native_check.py /absolute/nex-vision --vision

Author verified exact Git blobs:
d597cd46542f9a6102e619fa98946986a8009ae2 (stage codec);
606b0643c8a0a689c504ad74aeee678962f23033 (stage supervisor).

Real Linux subprocess, repeated synthetic edge-value records at
full Qwen context geometry (3,932,160 values): 45,713,320 stdout
bytes in 1.124 s; packed and verified file 31,457,304 bytes in
2.927 s (including an independent byte-by-byte block check).
SHA-256 b5734f50951b4c0e99098fa343a120e3cd965b08c3ce4b6deb6dde8c02d15d7f.
Exact binary64 bits including smallest subnormal and signed zero
were preserved by the host codec. Real child wall, stdout, stderr
and descendant-pipe limits passed; malformed/truncated/nonfinite
stream and nonfinite file refusal passed. These are transport
measurements with synthetic values, not model or runtime throughput.

Repository clone still fails DNS in author environment. The new
native staged runtime and integrated launcher fixtures are pending
independent exact-SHA execution; no official modern model assets
were downloaded or run. The fixture test requires staged and
uninterrupted PNG byte identity and compares each latent to the
independent Qwen/Klein reference. The launcher test simulates six
stages, interruption, receipt and tensor mutation, backend mismatch,
route mixing and idempotent completion.

Remaining: actual tokenizer/publisher weights and real recognizable
rain image, precision/RNG parity, accelerator work, block-level
resume and independent quality evaluation. Keep draft; do not
claim frontier quality or provider integration from this contract.
