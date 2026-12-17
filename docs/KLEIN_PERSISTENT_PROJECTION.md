# Persistent projected context for resumable Klein inference

Optional extension of the static conditioning route. Stage zero runs
Qwen and the initial Klein text projection, then commits a projected
binary64 context (kind 3, completed step 0) instead of the raw Qwen
context (kind 1). Every subsequent Euler process reads the same
verified projected context. Positional phases, current image states,
time modulation and all dynamic transformer blocks are recomputed.
The final VAE stage is unchanged.

The mode is bound to the immutable run identity as
conditioning=projected-context/1. The existing atomic stage commit
and chained SHA-256 receipts cover the new tensor. A raw context
cannot be used in place of a projected one even when shapes coincide.
Incomplete jobs reject a mode change; completed jobs remain idempotent.
No cross-version migration or cross-job cache is provided.

## Execution

Use the existing prepared job and verified model assets.

    python3 -B tools/klein_staged.py storage-plan --out /private/job --max-job-bytes 268435456 --projected-context

    python3 -B tools/klein_staged.py advance --out /private/job --nex /approved/nex --weights /approved/weights --qwen-manifest /approved/qwen-manifest.json --vae-source /approved/vae.safetensors --backend 0 --projected-context --allow-render

Retain --projected-context on subsequent advances. The fast reader,
valid prefix attention and storage budget remain optional independent
controls. For an existing job, storage-plan derives the recorded mode.
The native selector's bit 3 chooses projected context; bits 0 through
2 retain their previous meaning.

## Resource implications (analytical)

Reference shape 512 x 7680 changes to 512 x 3072. The binary64
checkpoint including its 24-byte header falls from 31,457,304 to
12,582,936 bytes (approximately 60% reduction). Across four Euler
processes the logical context payload read falls by 75,497,472 bytes
(72 MiB). Initial projection executes once rather than four times,
avoiding 36,238,786,560 projection MACs. The binary64 data type,
dynamic state precision, and output resolution are unchanged.

These figures exclude receipt verification, stdout, model I/O,
filesystem overhead and runtime allocations. Stage zero is now more
expensive and accesses both Qwen and Klein; it can require a longer
wall budget or different executor resources. Its actual peak memory
and latency are not measured. Phases are not persisted in this
version. Use the old route if stage zero cannot fit the executor.

## Evidence

    python3 -B tests/klein_persistent_projection_check.py
    python3 -B tests/klein_staged_launcher_check.py
    python3 -B tests/klein_staged_native_check.py /absolute/nex --projected-context

The first test executed successfully on Linux using exact Git blobs:
codec 570917aa5546bace1ef859130ee41b45506f5f60,
storage 158616b287859c21bb43a6369e0a94e0390523ec,
test 729168998acb4f1ab377d30125302514a03c8692.
It verifies descriptor and storage arithmetic, exact binary64 bytes
including subnormal and signed zero on the host, and raw/projected
kind rejection. It is not native inference.

The launcher fixture and native test are prepared, not yet executed
by the author. The native fixture compares projected context against
a dense independent oracle, rejects a wrong context kind, compares
each latent to the existing reference and requires the same PNG bytes
as uninterrupted inference. Linux and Apple Silicon CI remains
required. No original trained model rendering, measured acceleration
or quality claim. Main, defaults, tolerances and historical goldens
are unchanged.
