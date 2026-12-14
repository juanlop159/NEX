# Detail-aware training through exact Heun trajectories (experimental)

This extension to #116 optimizes generated continuous decoded RGB rather
than only velocity targets. It retains the frozen learned codec and base
prior and updates the residual attention parameters only. It is a bounded
scalar reference, not a production diffusion transformer or image model.

## Discrete adjoint

For a step of size dt, v0=v(x,t), y=x+dt*v0,
v1=v(y,t+dt), x_next=x+dt*(v0+v1)/2.
Given adjoint L at x_next, dv1=dt*L/2; dy=J_v1^T dv1;
dv0=dt*L/2+dt*dy; dx=L+dy+J_v0^T dv0.
Accumulate both velocity parameter gradients; include the immutable base
velocity Jacobian and frozen decoder input derivative. Recompute intermediate
proposals/activations on backward rather than storing all attention matrices.
Euler remains available as a control and reduces to the existing #116 objective
when the spatial weight is zero. Forward uses the same sampler as generation.
Gradient path is for gain 1; evaluation can measure zero-gain frozen prior.

The terminal objective in normalized RGB is reconstruction MSE plus
spatial_weight times the mean squared error of horizontal/vertical
adjacent-pixel differences plus temporal_weight times the mean squared error
of consecutive-frame differences. Unpatch before differentiating these
differences; cross-patch edges are not omitted. True change is compared to
predicted change; no blanket smoothing objective. Each category is divided
by its own channel-pair count. Report six metrics:
[objective, RGB MSE, spatial MSE, temporal MSE, patch-seam MSE, within-patch MSE].
Empty temporal/seam domains are reported as 0 by convention, not evidence
of improvement. The latter two are diagnostic subsets of spatial error.
Decode derivatives use continuous outputs before RGB clipping and rounding.

## Train and evaluate

Use existing latent-training.json, residual-attention.json from #116,
and separate latent-heldout.json. Commands (absolute tool paths if outside repo):

    nex run tools/creator_heun_detail_gradient.nex 211 2 1 750 1000
    nex run tools/creator_heun_detail_train.nex 0 211 2 1 750 1000 3 50 1 0 0
    nex run tools/creator_heun_detail_eval.nex 0 9182 2 1 750 1000

Train arguments mode, seed, steps (1..8), sampler 0 Euler/1 Heun,
spatial and temporal weights q1000 (0..4000), updates (0..32), max
coordinate step q1000 (1..100), repeats (1..2), guard 0/1, per-metric
increase budget q1000000 (0..1000000). Gradient arguments omit mode,
updates/rate/repeats/guard/budget. Evaluation mode, seed, steps, sampler,
weights. Mode -1 computes without writing. Output checkpoint
heun-detail-attention.json remains compatible with residual attention
generation, use a separate directory or explicitly copy it to the
expected residual-attention.json name. Report heun-detail-training.json
contains six-metric history and accepted_rate per attempted update
(zero for refusal). Scale gradient by max absolute coordinate, minimum
denominator 1e-12; try at most 8 halvings. Accept strictly lower weighted
objective; guard=1 additionally bounds every diagnostic metric increase
relative to the preceding update. This is a training-set, per-update
constraint, not a held-out guarantee. It can refuse every update.
Budget accumulates over multiple updates; choose zero for strict monotonicity.

Held evaluator verifies identical frozen parent and attention shape/mask,
reports before, after and no_attention, with same seeded noise bank.

## Independent offline selection

Use latent-calibration.json and latent-confirmation.json, disjoint from
training and from each other. Scores are RGB8 MSE, spatial difference MSE,
temporal difference MSE, cross-patch seam MSE and interior MSE, all in
byte units. Each row [clip,seed,RGB,edge,change,seam,inside].
Compare against original residual attention at full gain, not an
artificially weakened comparator. Every metric must be nonincreasing
for every clip/seed. Choose strictly lower sum of RGB+edge+change MSE
among trials at fitted gain 0,250,500,750,1000 q1000. If none qualifies,
return -1 (use original checkpoint at full gain). Zero means fitted
checkpoint at zero gain (base prior), distinct from -1. Ties keep the
earlier choice. No automatic checkpoint replacement.

    nex run tools/creator_heun_detail_calibrate.nex 0 4 1 123 124
    nex run tools/creator_heun_detail_confirm.nex 0 4 1 311 312 -1

Last arg to confirmation is the selected gain, not necessarily -1.
Report separate files; confirmation never reads calibration file or
chooses a new gain. Negative confirmation is a negative result; do not
promote. Same sampler, seed list, geometry and condition within each
comparison. Neither the guard nor this test proves perceptual quality.

## Verification

    python3 -Bu tests/neural_heun_detail_check.py /absolute/path/to/nex
    python3 -Bu tests/neural_heun_calibration_check.py /absolute/path/to/nex

Both accept --route run or interpret. Finite differences on Q/K/V/O,
Euler equivalence, Heun independent forward, held loss, zero-attention
control, protected metrics, strict calibration fallback, disjoint
motion/occlusion confirmation, no data at generation, immutable parent
and malformed input refusals. Independent Python reference uses full
pixel layout and numerical differences. Optional neural_generation_suite.py
--parents now includes eight suites; no default IMAGE registry change.

Separate local PyTorch float64 arithmetic check, NOT a NEX runtime
execution: synthetic 3-frame 4x4 random input, 136 attention parameters,
3 Heun steps, independent explicit spatial/temporal pair gradients
versus autograd max abs difference 3.47e-18; discrete adjoint accumulated
over both velocity calls vs autograd max abs difference 8.67e-19.
This only verifies mathematics on that fixture. No actual NEX
training result, M4/native/full CI, held motion gain or quality claim
yet. #116 duplicate history row declarations fixed in two parent
commits; corrected parent needs rerun. No main, existing goldens,
tolerances or defaults changed.
