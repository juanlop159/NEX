# Original-weight execution readiness and work admission

The native synthetic Qwen/Klein/VAE image proof is recorded in
KLEIN_END_TO_END_NATIVE_EVIDENCE.md. This follow-up prepares the actual
publisher checkpoint run without claiming that it has happened.

## Explicit, reproducible assets

examples/creator/qwen3-4b-bf16-manifest.json pins the three original
Qwen/Qwen3-4B shards to revision
3101254bbe4169895668a0e7653c3fd1f313576e. The revision-specific raw Git
LFS pointers were independently inspected on 2026-12-15:
- https://huggingface.co/Qwen/Qwen3-4B/raw/3101254bbe4169895668a0e7653c3fd1f313576e/model-00001-of-00003.safetensors
- https://huggingface.co/Qwen/Qwen3-4B/raw/3101254bbe4169895668a0e7653c3fd1f313576e/model-00002-of-00003.safetensors
- https://huggingface.co/Qwen/Qwen3-4B/raw/3101254bbe4169895668a0e7653c3fd1f313576e/model-00003-of-00003.safetensors

The publisher model card marks Qwen3-4B Apache-2.0. Operator approval,
license review and full content hash/descriptor verification remain
required. The file identities are not a claim that BF16 reproduces
the publisher's FP8 text encoder or tokenizer preparation exactly.
The existing tokenizer manifest is separate and must still be approved.

Qwen shards total 8,044,982,000 bytes; the original Klein transformer
requires 7,751,105,712 bytes and VAE source 168,120,878 bytes. Known
original files total 15,964,208,590 bytes (14.87 GiB), excluding derived
decoder, optional IO sidecars, tokenizer files, runtime, download
scratch and job artifacts. Do not treat this as RAM or total disk use.

    python3 -B tools/klein_asset_inventory.py --weights /approved/weights --qwen-manifest examples/creator/qwen3-4b-bf16-manifest.json --vae-source /approved/vae-original.safetensors

Optionally add --packed-weights. This metadata-only command lists
missing, aliased, wrong-sized and nonregular files and reports free
space on the weight filesystem if available. Derived sidecars/decoder
have no exact size in this check; they still require full verification.
It does not download, create, hash, modify or execute assets. A
successful inventory is not authorization to render.

## Analytical work plan and per-stage admission

    python3 -B tools/klein_staged.py work-plan --out /private/prepared-job --valid-prefix --projected-context

The plan uses the actual prepared token count and original model
geometry; it reports separate matrix, causal/joint attention and
padded convolution MACs for context, each of four Euler intervals,
and decoder. The plan derives recorded numerical modes on resume.
The optional --max-stage-macs is also supported by advance and
advance_many. A refusal occurs before runtime hashing, model audit,
run identity publication or child launch. No mode mismatch can be
hidden by the new admission limit on an incomplete job. Default
admission and numerical operations remain unchanged.

A MAC denotes a multiplication-accumulation, not an individual FLOP.
Counts omit scalar elementwise work, normalization, exponentials,
validation, storage and runtime overhead. Attention counts represent
logical score and weighted-value products. Dividing a stage count
by the allowed child seconds gives necessary logical throughput,
not predicted latency. The plan is not a GPU throughput benchmark
or an OS resource quota.

For 64 valid out of 512 tokens, four steps, prefix and projected modes:

| Resolution | Reference MACs | Optimized MACs |
| --- | ---: | ---: |
| 64x64 | 8119403216896 | 8019746553856 |
| 128x128 | 8799209390080 | 8699552727040 |
| 512x384 | 19103642025984 | 19003985362944 |
| 512x512 | 23005729914880 | 22906073251840 |

At 128x128 the optimized stages require:
context 1350656851968 MACs; each Euler 1817822625792;
decoder 77605371904. This identifies dense transformer execution,
not merely disk traffic, as a major outstanding bottleneck. Use a
real native accelerator benchmark and the authorized host capacity
before attempting full weights.

## Actual local validation

    python3 -B tests/klein_work_plan_check.py
    python3 -B tests/klein_asset_inventory_check.py

Both passed in the Linux author environment after matching Git blobs:
tools/klein_work_plan.py 6747f15e2b22babdd5eb751854a1352855556008;
tests/klein_work_plan_check.py c758ed06525f066494be48d78d089ff541878d9a;
tools/klein_asset_inventory.py d0b58b57ec84f162b6fdc5533257dd2e8619b65d;
tests/klein_asset_inventory_check.py 296431907317216b38b072e078aaef9ae80d7a31.
The count test checks a small independent geometry and all six stage
limits at four reference resolutions. The inventory uses real local
temporary files and verifies missing, alias, zero and wrong sizes.
The launcher mock test and full native CI remain pending.

The author executor reports about 5.8 GiB total RAM and cannot resolve
huggingface.co from its container. The original weights are not
provisioned here. This is not a limitation on the user's device or
on all authorized executors. No remote download or paid service was
started. No new pretrained image or measured generation time is
claimed; main, golden and tolerance contracts remain unchanged.
