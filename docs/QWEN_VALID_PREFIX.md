# Qwen valid-prefix attention (experimental)

Qwen's causal attention never reads keys or values beyond the valid
right-padded token prefix. The baseline still projects K/V for all
512 positions and repeatedly flattens them for grouped query heads.
The optional route projects K/V only for the valid prefix and shares
the flattened buffers within each query group.

All queries, including padded queries, retain their original positions,
causal boundaries, score block sizes, residuals, feed-forward layers,
and intermediate taps. The full 512-position context still reaches
Klein. This is not text-token truncation, approximate attention, or
a change to the downstream model. Existing defaults are retained.

## Execution

Use the same verified assets and job preparation as KLEIN_STAGED.md.
Select the mode at the first advance and retain it throughout the job:

    python3 -B tools/klein_staged.py advance --out /private/job --nex /approved/nex --weights /approved/weights --qwen-manifest /approved/qwen-manifest.json --vae-source /approved/vae.safetensors --backend 0 --valid-prefix --allow-render

The optional --fast-reader and --max-job-bytes controls remain
independent. The run record adds attention=valid-prefix/1 only for
the new mode; incomplete jobs refuse attention mode changes.
Native creator_klein_stage modes are a bit field: bit 0 original
model, bit 1 span reader, bit 2 prefix attention. Modes 0..3 are
unchanged. No cross-revision resume is implied.

## Operation accounting

For N padded positions, L valid positions, D input width, Hkv KV heads,
head dimension Dh and B executed blocks, the K/V projection MAC counts
are 2*B*N*D*Hkv*Dh and 2*B*L*D*Hkv*Dh respectively.

For the reference Qwen geometry N=512, L=64, D=2560, Hkv=8, Dh=128,
B=27, this removes 63,417,876,480 of 72,477,573,120 K/V projection
MACs (87.5% of that component). The remaining 9,059,696,640 MACs
are not the full encoder cost. Q projections, attention, output
projections, MLP, I/O and validation remain. Counts do not establish
latency, memory high-water mark, or whole-model speedup.

## Verification and boundaries

Independent author-side JavaScript synthetic causal attention:
60 geometry/padding cases, 1,460 query rows, full keys versus valid
prefix, bit-identical numeric outputs. This checks the mathematical
mask equivalence, not NEX execution or model quality.

    python3 -B tests/qwen_valid_prefix_check.py /absolute/nex
    python3 -B tests/klein_stage_span_check.py /absolute/nex --valid-prefix
    python3 -B tests/klein_staged_launcher_check.py

Native tests compare complete context rows against the dense oracle
and the baseline across valid lengths, nonuniform positions, tile
sizes and both execution routes; scalar baseline bytes must agree.
Vision uses the pre-existing context tolerance. Tests also require
combined span/prefix stage PNG parity, and mocked launcher recovery
and identity refusal. Actual native timing and CI remain pending.

The optimization assumes finite legal reference activations. Since
unused padded K/V projections are no longer evaluated, an error
specific to their numerical evaluation may not occur on the new route.
No original pretrained rendering, measured speedup, GPU parity or
production image quality is claimed. Main and historical goldens
remain unchanged.
