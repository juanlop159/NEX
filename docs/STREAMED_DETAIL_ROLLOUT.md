# Streamed decoded trajectory optimization

Combines the validated row-local attention implementation in #118 with
the continuous full-frame RGB/spatial/temporal objective in #117.
The forward trajectory retains accepted latent states only, recomputes
each velocity evaluation on backward, and uses sparse-row probability
recomputation for each reverse pass. No quadratic attention probability
matrix is required. Global work remains quadratic; the full trajectory
still stores O(steps*tokens*latent) states and other working arrays.

Euler and Heun use their exact discrete adjoints. For Euler, dV=dt*dX
and dXprev=dX+J_V^T*dV. For Heun, compute the proposal y=x+dt*v0,
dV1=dt*dX/2, dy=J_v1^T*dV1, dV0=dt*dX/2+dt*dy, then
dXprev=dX+dy+J_v0^T*dV0. Both calls accumulate weight gradients;
the frozen prior contributes its Jacobian without weight updates.
The frozen nonlinear decoder contributes its input derivative.
The terminal function is unchanged from #117. Only residual attention
weights train; no codec/prior/default changes.

Input residual-attention.json, latent-training.json (streamed schema:
up to 256 tokens per clip, 512 total), latent-heldout.json separate.

    nex run tools/creator_stream_rollout_gradient.nex 211 1 1 750 1000
    nex run tools/creator_stream_rollout_train.nex 0 211 1 1 750 1000 1 25 1 0 0
    nex run tools/creator_stream_rollout_eval.nex 0 9182 1 1 750 1000

Arguments match #117. Output stream-rollout-attention.json (same
checkpoint format), stream-rollout-training.json (six metric history,
accepted update sizes) and stream-rollout-heldout.json. Mode -1 runs
preflight without writing. To generate, copy the selected checkpoint
to stream-attention.json in a fresh output directory and invoke the
existing streamed generator. Guarded training can refuse all updates;
held metrics may regress even if training decreases.

The quantized offline calibration/confirmation procedure extends #117
to larger layouts, with unchanged full-attention comparator, same
seed/conditions/geometry, per-clip/seed all-metric guard, gains
0,250,500,750,1000, and -1 original-checkpoint fallback. No automatic
promotion. Keep calibration and confirmation files separate.

    nex run tools/creator_stream_rollout_calibrate.nex 0 1 1 123 124
    nex run tools/creator_stream_rollout_confirm.nex 0 1 1 311 312 -1

Replace -1 with the selected gain when appropriate; do not tune using
confirmation. Reports include original, selected scores and guard.

## Audit

    python3 -Bu tests/neural_stream_rollout_check.py /absolute/path/to/nex
    python3 -Bu tests/neural_stream_rollout_calibration_check.py /absolute/path/to/nex

Small Euler/Heun dense NEX parity; independent dense forward and
finite differences on 72 tokens; one guarded and unguarded update,
held metrics, generation without training/held files; separate
72-token constructed calibration/confirmation controls. Tests accept
--route run or interpret. neural_generation_suite.py --parents now
covers 12 suites. Standard subprocess timeout remains 180 seconds.
For diagnostic reruns only, explicitly set NEX_TEST_TIMEOUT_SECONDS=600
(1..1800 allowed). Audit report records this value. A diagnostic PASS
is not a PASS under the original 180-second budget. No numerical
tolerance or golden changes.

Independent local PyTorch float64 arithmetic check, not NEX execution:
72-token temporal mask, 2-step Euler and Heun, random linear frozen
prior/decoder and spatial/temporal objective, manual discrete adjoint
with streamed row VJPs versus dense autograd both max absolute weight
gradient error 4.34e-19. The test does not establish runtime parity,
memory savings in total RSS, convergence on realistic clips or visual
quality. Actual NEX, M4, native and full CI validation pending.
