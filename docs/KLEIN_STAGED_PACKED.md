# Packed feature-major weights in resumable Klein inference

This opt-in route connects the existing independently verified
feature-major output projection sidecars to the staged prompt-to-image
pipeline. Original weights, precision, multiplication grouping and
model architecture are unchanged. The sidecars only rearrange existing
BF16 words. The original model remains necessary.

## Prepare once on an approved executor

Use the existing publisher-audited transformer and the documented
packer; the following is an explicit, potentially expensive operator
action, not an automatic download or conversion:

    python3 -B tools/klein_packed_assets.py plan
    python3 -B tools/klein_packed_assets.py pack /approved/weights/klein-transformer.safetensors /approved/weights/klein-double-io.safetensors /approved/weights/klein-single-io.safetensors

The stage supervisor requires both sidecars under the weight directory,
verifies each against the audited source with the existing packer, and
binds their proof to the run identity. The files must be distinct from
each other and the original assets. Missing, changed, aliased or
unverified sidecars fail closed. No implicit baseline fallback.

    python3 -B tools/klein_staged.py advance --out /private/job --nex /approved/nex --weights /approved/weights --qwen-manifest /approved/qwen-manifest.json --vae-source /approved/vae.safetensors --backend 0 --packed-weights --projected-context --fast-reader --valid-prefix --max-stages 6 --allow-render

Choose the layout at the first advance and retain it on resume.
The immutable staged run records weights_layout=feature-major/1 and
the sidecar reports. Native selector bit 4 enables packed weights;
bits 0..3 remain unchanged. The stage-zero and final VAE computations
do not consume sidecars. A batch retains its verified asset report
only in memory under the existing trusted-filesystem contract.
Default single-stage execution still audits all selected assets.

## Analytical accounting

For reference hidden width 3072, 24 heads, FF width 9216 and FF
panel 128, each output projection feature group reads 3072 separate
OI row ranges in the baseline and one contiguous IO range in the
packed path. Five double blocks (two streams each) and 20 single
blocks give 30*(24+72)=2880 such groups per Euler evaluation:
8,847,360 versus 2,880 logical ne_slice calls for these projections.
The other model projections, descriptor validation, actual weight
bytes and numerical MACs are not reduced by this layout alone.

The two additional BF16 payloads total 2,264,924,160 bytes (about
2.11 GiB), excluding headers and original files. Initial packing and
complete verification can be expensive, including extra reads of the
original file. The job storage budget covers the job directory, not
externally stored weights. Logical slice counts do not establish
physical I/O, memory usage or wall time.

## Verification

    python3 -B tests/klein_stage_packed_check.py
    python3 -B tests/klein_staged_launcher_check.py
    python3 -B tests/klein_staged_native_check.py /absolute/nex --projected-context --packed-weights

Author-side Linux independent test PASS with actual synthetic BF16
words and local files: exact transpose, one audit across six accesses,
mutation, alias, missing-file and invalid-proof refusal.
Exact Git blobs checked:
tools/klein_stage_packed.py e396f1ad63707ea962d969bd901da3e8b8b14b75,
tools/klein_stage_session.py 7e5c1c014fbafd6460eda756524f2e13db8fbc78,
tests/klein_stage_packed_check.py 3e3156bf0a629fc034534b96b026257d9a357792.
The test uses an independent tiny verifier callback, not the real
publisher asset audit or inference.

The native test builds actual tiny safetensors sidecars using the
existing packer, rejects a missing sidecar, compares every latent
to the independent oracle, and requires the same final PNG as
the uninterrupted original-layout route. Integrated launcher and
native CI remain pending. No measured speedup, real-weight render,
quality claim or change to main, defaults, tolerances or goldens.
