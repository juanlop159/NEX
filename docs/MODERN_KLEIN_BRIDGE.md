# Original FLUX.2 Klein 4B transformer bridge (research candidate)

Purpose: move beyond a synthetic joint-flow checkpoint and prepare an
actual modern pretrained image transformer for local NEX inference. This
does NOT yet generate an image from a prompt. No downloaded real weights,
full transformer execution, decoder, Qwen encoder, or visual fidelity
has been demonstrated at this revision.

## Publisher profile and provenance

- Model: black-forest-labs/FLUX.2-klein-4B (distilled, not the base or 9B model).
- Original transformer file: flux-2-klein-4b.safetensors.
- Publisher card/file license: Apache-2.0. Other required assets have
  separate licenses and must be reviewed separately.
- Publisher SHA-256:
  ec3d4e733a771f61c052fb4856c48b336c55eaf2c65487c2a1faeb9bbda7a343
- File bytes: 7,751,105,712. Expected BF16 payload: 7,751,089,152.
- Profile derived from the publisher's original model architecture:
  128 visual features, 7,680 context features, hidden width 3,072,
  24 heads of 128, FF width 9,216, 5 double and 20 single blocks,
  4 positional axes of 32, theta 2000, no guidance embedding.
- 149 expected tensor descriptors, 3,875,544,576 parameters.
  The difference between the pointer size and computed payload is
  16,560 bytes (header/prefix), a useful consistency check, not proof
  of actual names, dtype, descriptor order or full checkpoint integrity.

Sources:
https://huggingface.co/black-forest-labs/FLUX.2-klein-4B
https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/raw/main/flux-2-klein-4b.safetensors
https://github.com/black-forest-labs/flux2/blob/main/src/flux2/model.py
https://github.com/black-forest-labs/flux2/blob/main/src/flux2/sampling.py
https://github.com/black-forest-labs/flux2/blob/main/src/flux2/util.py

These are provenance references for independently implemented adapters,
not redistributions of publisher weights. Obtain assets separately only
with the operator's explicit consent. Do not download as part of CI.

## Local immutable model audit

    python3 -B tools/klein_checkpoint_audit.py
    python3 -B tools/klein_checkpoint_audit.py /absolute/flux-2-klein-4b.safetensors

First command produces a geometry census; second requires actual size,
entire SHA-256, original tensor names, exact shapes, BF16 dtype, contiguous
ranges and stable file identity. Failure is not compatibility. A successful
audit is file identity/metadata evidence, not inference evidence.

The NEX alias adapter derives each block's view from the validated
original file index and uses the existing OI range readers. No 7.75 GB
copy, reserialization or full tensor materialization is required for the
aliases. It maps the original publisher names into the existing local
single/dual/readout interfaces. It does not validate the full file hash
inside NEX; the external audit and immutable local files are prerequisites.

## Optional packed I/O

    python3 -B tools/klein_packed_assets.py plan
    python3 -B tools/klein_packed_assets.py pack SOURCE DOUBLE_IO SINGLE_IO
    python3 -B tools/klein_packed_assets.py verify SOURCE DOUBLE_IO SINGLE_IO

Forty output projection matrices are grouped into two sidecar files (20
each), independently converted and checked by the audited feature-major
converter from #131. Originals are unchanged. Expect substantial extra
disk use and one-time conversion/verification time. Packing the pair is
not atomic: a successful first sidecar may remain if the second fails.
Never treat an incomplete pair as a verified asset set. Do not
overwrite or automatically delete previous files. The full original
file hash must match each sidecar's verification report.

## Explicit diagnostic contract

Use a fresh private working directory. Put the audited transformer in
klein-transformer.safetensors (a trusted local link to the immutable
file is acceptable). The optional packed variant uses verified
klein-double-io.safetensors and klein-single-io.safetensors.

    nex run /absolute/NEX/tools/creator_klein_index.nex
    nex run /absolute/NEX/tools/creator_klein_schedule.nex 1024 4

The index command validates the full expected geometry without reading
weight payload. The schedule command is weight-free. Neither establishes
that the model can generate a meaningful image.

For a model evaluation, supply klein-velocity.json with schema
nex-klein-velocity/1, geometry [128,7680,24,128,9216,5,20],
opts [image_count,text_count,tile,panel,ff_window,backend_placeholder],
image and context as ragged token tiles, flattened four-axis IDs
(text then image), axes [32,32,32,32], time in [0,1].
The backend is set by the second CLI argument, not by the JSON.

    nex run /absolute/NEX/tools/creator_klein_velocity.nex 1 0

Mode 0 permits explicitly small synthetic geometry; mode 1 requires the
published 4B geometry. Backend 0 is scalar, 1 requires the opt-in Vision
host. The input consists of already prepared latent tokens, encoded
context and positional IDs. This interface does not implement the
publisher's tokenizer or Qwen, noise RNG, VAE, latent packing/normalization
or reference image conditioning.

For denoising, use the same JSON file with schema nex-klein-step/1,
steps=4 and step=0..3 instead of time, then call:

    nex run /absolute/NEX/tools/creator_klein_step.nex 1 1

Or use creator_klein_packed_step.nex with both verified IO files. The
output is a sequence of latent tiles for the next step, NOT an image.
The shift and Euler update are FP64 reference equations. Publisher
BF16 execution and schedule rounding are separate parity gates.
Explicit schedule, input IDs, context and noise must be independently
matched to the publisher before any compatibility claim.
Actual runtime/size limits apply, including JSON/parser limits, bounded
tiles, array sizes and work caps. Do not claim that a full context fits
the diagnostic's JSON transport without measuring it.

## Tests and next gate

    python3 -B tests/modern_klein_velocity_check.py
    python3 -B tests/modern_klein_schedule_check.py
    python3 -B tests/modern_klein_velocity_check.py /absolute/nex
    python3 -B tests/modern_klein_schedule_check.py /absolute/nex --full-header
    python3 -B tests/modern_klein_velocity_check.py /absolute/nex-vision --vision
    python3 -B tests/modern_klein_schedule_check.py /absolute/nex-vision --vision

The synthetic fixture uses publisher names with tiny dimensions and
checks independent FP64 input/time modulation, whole-block composition,
schedule boundaries, Euler update, packed/unpacked output identity and
negative controls. The optional full-header fixture creates a sparse
logical multi-GB file with synthetic descriptors and zero payload; it
must never be used as a real checkpoint or evidence of model inference.
A filesystem without sparse support should omit that flag.

Developer sandbox: exact audit Python blob b19221ad6c03e004e7c8945df37bd8607c078b15
was copied locally and matched using git hash-object. Its census and
isolated descriptor checks passed (missing/extra/name, dtype, shape);
file I/O helpers were stubbed and not exercised. No actual checkpoint
was obtained. Full repository checkout was blocked by DNS, so NEX
execution tests have not run in the author sandbox.

Next: audit actual local file, obtain a publisher-verified small
single/dual layer fixture with real weights, compare actual transformer
velocity to official implementation on identical prepared inputs,
measure normal vs packed storage and CPU/GPU memory, then close the
Qwen context, VAE, initial noise and real PNG gates. Preserve all
existing conformance tests and numerical goldens. No claims of
competitive quality, speed, native self-hosted inference or video.
