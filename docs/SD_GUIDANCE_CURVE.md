# Temporal guidance curves with camera keyframes (experimental)

This combined research lane preserves camera #67 and guide-rescale #64
as separate, immutable parents. It adds time-varying **rescale strength**,
not a new model, motion estimator, trained temporal denoiser or dynamic CFG
scale. Positive/negative token contexts, weights, sampler step count, CFG
scale, policies and latent field remain fixed within a sequence.

## Render job

Use examples/creator/sd15-transition-guidance-loop.json as
sd15-transition.json. The optional keys are:

    "guidance": 7.5,
    "guidance_rescale_keys_q8": [[0,0],[1,128],[2,256],[3,128],[4,0]],
    "guidance_rescale_ease": 0

Each key is [frame, strength_q8], with integer strength 0..256
representing 0..1. The first key is at frame 0, the last at frames-1,
frames are strictly increasing, and 2..120 frames are supported.
Interpolation is piecewise linear (0) or exact rational cubic
smoothstep (1); relative displacement rounds ties away from zero.
CFG scale must be >1 and <=30. Do not combine a curve with the constant
guidance_rescale field, even if zero. Still-image jobs reject curves;
use the constant setting there. The current NEX JSON parser maps
booleans to numbers; independent Python verification rejects aliases.

The selected strength goes into the existing NEX variance adjustment at
each denoising step for that frame. CLIP is unchanged, so immutable
cross-attention K/V retention is still admissible. Repeated crops are
only interchangeable when their exact sampled Q8 strengths also match.
The fixed field still provides no guarantee of learned semantic motion.

## Author before opening checkpoints

Copy examples/creator/camera-guidance-plan.json as camera-plan.json.

    nex run "$NEX_ROOT/tools/creator_camera_plan.nex"

The legacy planner remains schema nex-camera-plan/1 if no curve is
specified. With a curve it emits nex-camera-plan/2, each frame row is
[frame, crop_y_in_units, crop_x_in_units, canonical_source, strength_q8],
and call counts are derived without reading weights. For the supplied
five-frame loop, sources [0,1,2,1,0] require three evaluations and two
reuses, with twelve planned U-Net calls at two DDIM steps and dual CFG.
Without the temporal curve, the same loop could reuse frame 0 for frame 2.
These are static counts, not measured latency or actual rendered pixels.

## Preview, render and recover

    nex run "$NEX_ROOT/tools/creator_sd15_transition.nex" -2 12
    nex run "$NEX_ROOT/tools/creator_sd15_transition.nex" -1 2

The sequence manifest records the complete sampled curve and the
nonzero strength of the selected frame (frame 0 in batch mode).
The source ledger reports actual render-equivalence, not only camera
coordinates. The audited batch, single-frame render, profile and
finalization share this contract. The existing durable driver retains
the entire job and refuses a modified curve when resuming.

Use the verified pinned checkpoints and existing CREATOR.md commands.
The optional real-weight test driver accepts --frames, --fps,
--guidance-rescale-keys-q8 and --guidance-rescale-ease, alongside the
camera-path options. The key file is a JSON list of [frame,q8] pairs.
The default three-frame, 12 fps job is unchanged. Matched full mode
rechecks each independent single-frame manifest and RGB; the batch
audit and recovery validate the same independent strength-aware source
ledger. No automatically varied text or model weights.

## Gates

Run the exact clean combined checkout:

    sh build.sh
    python3 tests/sd15_guidance_curve_check.py bin/nex-linux-amd64
    python3 tests/sd15_camera_plan_check.py bin/nex-linux-amd64
    python3 tests/sd15_sequence_resume_check.py bin/nex-linux-amd64
    python3 tests/sd15_batch_audit_check.py
    python3 tests/sd15_render_profile_check.py
    sh test.sh

For physical Apple Silicon use bin/nex-darwin-arm64. The hosted process
registry includes the curve probe. The independent oracle uses rational
arithmetic, verifies strict manifest types and compares source ledgers.
Real-weight full-mode pixels, native sampler parity and the combined
exact-checkout CI must pass before promotion. The existing local
isolated execution used a verified frozen Linux CI binary; it is not
a build of the full combined commit. Do not alter active #64, #67 or
Codex's Vision jobs to use this branch. No quality or speedup claim.
