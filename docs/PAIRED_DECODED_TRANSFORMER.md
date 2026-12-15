# Paired decoded trajectory training (experimental)

This branch addresses the negative result in #121/#122: lower velocity
loss did not imply better decoded RGB or text alignment. It keeps the
frozen visual parent, frozen CLIP, factorized Transformer architecture
and #123 cached sampler. It trains only the stack weights and preserves
the input checkpoint as an independent reference. This is small scalar
research, not a pretrained or production-quality generator.

## Objective and adjoint

For two distinct caption contexts A and B, pair two actual target clips
X and Y of identical geometry. Generate P and Q from exactly the same
initial latent noise and numerical schedule. Define D(u,v) as the
continuous RGB MSE plus spatial and temporal difference MSE with
explicit weights, as in #117. Minimize

    (D(P,X) + D(Q,Y))/2 + pair_weight * D(P-Q,X-Y)

This supervises the *change that the caption should induce* rather than
rewarding bad outputs for an incorrect caption. It is not a contrastive
embedding score, and two arbitrary captions do not guarantee a semantic
relationship. For the final output gradients, add half of each matched
loss derivative and the positive/negative paired difference derivative.
Backpropagate through the frozen nonlinear decoder into both latent
trajectories, then through every Euler/Heun step. Both the frozen visual
parent's input Jacobian and the full Transformer input/parameter
derivatives contribute. The visual parent and CLIP weights never update.
Only latent states are retained across steps; recompute derivative
intermediates. Forward uses the #123 cache privately per rollout and
the same reference arithmetic. All gradients here are at gain 1.

The 13 metrics are [total objective, six matched-average metrics,
six paired-difference metrics]; each six is [weighted objective, RGB,
spatial, temporal, patch-seam, within-patch MSE]. Pair and matched
terms use continuous pre-clipping RGB. Empty temporal/seam domains
report 0, not proof of quality. No smoothing or adversarial negative
reward. The quality guard optionally refuses an update when *either*
target's RGB/spatial/temporal/seam/interior metric or any difference
metric increases beyond the declared absolute budget. Guard is per
pair and noise draw, relative to the preceding update; use budget 0
for strict nonincrease. An update must strictly reduce total loss.
Refusal is legitimate; do not force convergence.

Pair bank: two clips form one pair; three to eight use adjacent cyclic
pairs, including last-to-first. Each pair has 1..2 shared noise draws.
Exact identical contexts or identical targets refuse; no arbitrary
semantic negative mining or automatic pairing of unrelated data.
Caller must ensure meaningful captions, matched geometry, suitable
pair provenance and disjoint splits. The existing #121 token dataset
schema and bounds apply. These are tiny bounded controls.

## Train and evaluate

Use factorized-flow.json as immutable #122/#123 input and paired
token-training.json as documented in #121 (no numeric text labels).
Keep token-heldout.json and token-confirmation.json independent.

    nex run tools/creator_paired_trajectory_gradient.nex 211 2 1 750 1000 500
    nex run tools/creator_paired_trajectory_train.nex 0 211 1 1 750 1000 500 1 25 1 1 0
    nex run tools/creator_paired_trajectory_eval.nex 0 1 9182 1 1 750 1000 500

Train args mode (-1 preflight, 0 write), seed, steps 1..8, sampler
0 Euler/1 Heun, spatial/temporal/pair weights q1000 (0..4000),
updates 0..16, max-coordinate rate q1000 (1..100), repeats 1..2,
guard 0/1, per-metric increase budget q1000000 (0..1000000).
Gradient command uses seed, steps, sampler and weights.
Outputs paired-factorized-flow.json (same existing checkpoint schema)
and paired-trajectory-training.json (13-metric history and accepted
rates, zero means refusal). No original model overwrite.

Eval args mode, split 1 held/2 confirmation, seed, steps, sampler,
three weights. Reports neutral, before, after and swapped metrics:
swapped uses the same two targets/noise but interchanges contexts.
Reports strict per-pair guard against both original stack and neutral.
No implication that lower paired loss means real semantic alignment.

## Conservative quantized selection

Use independent token-calibration.json (same schema, separate
provenance) and token-confirmation.json. These tools quantize predicted
and target RGB to bytes before scoring. Difference arrays are signed,
not clipped after subtraction. Compare against the neutral visual
parent and original full-gain stack. Candidate gains 250,500,750,1000
must pass strict per-target and pair metric guards relative to both
references and strictly improve the weighted objective against both.
If none qualifies, keep the original stack (-1) only if it improves
the neutral reference and passes its guard, otherwise neutral (0).
No automatic checkpoint replacement or default changes.

    nex run tools/creator_paired_trajectory_calibrate.nex 0 9182 1 1 750 1000 500
    nex run tools/creator_paired_trajectory_confirm.nex 0 311 1 1 750 1000 500 0

Last arg to confirm is the selected choice, not necessarily 0.
Confirmation does not read calibration data and never retunes.
It reports both strict guard flags, which can fail on new data.
A fallback may fail the guard against the other reference; this is
reported, not hidden. Negative results must prevent promotion.
Calibration/confirmation reports do not authenticate encoder bytes.

For manual generation only, use a fresh directory and copy the
desired checkpoint to factorized-flow.json; existing cached generation
accepts it without any training files. Choice 0 means neutral gain 0,
-1 means original checkpoint at gain 1, positive means paired
checkpoint at that gain. Multi-file writes are not atomic.

## Verification

    python3 -Bu tests/neural_paired_trajectory_check.py /absolute/path/to/nex
    python3 -Bu tests/neural_paired_calibration_check.py /absolute/path/to/nex

Independent scalar forward/finite-difference checks for Euler/Heun,
paired RGB and edge/change objectives, nonlinear frozen prior and
decoder, sampled stack gradients, guarded/unguarded updates, held
and confirmation metrics, duplicate-context refusal and generation
without datasets. Quantized calibration oracle checks exact neutral
fallback, varied candidate and disjoint confirmation. Both accept
--route run or interpret. Optional audit --parents now covers 22 suites.
No numerical tolerance or golden changes.

Actual local mathematical verification, NOT NEX: two shared-noise
nonlinear trajectories, random 5-dimensional latent, 35 trainable
velocity weights, 2 frames of 4x4 RGB, 3 Euler or Heun steps.
Manual paired pixel/edge/change gradient and discrete adjoint against
independent PyTorch float64 autograd: identical objective for both,
max parameter gradient errors 5.55e-17 (Euler), 1.39e-16 (Heun).
This is a simplified independent nonlinear model, not the full stack.
Actual NEX execution, training/held results, M4/native/full CI and
real licensed model/semantic/perceptual benchmarks remain pending.
#122/#123 focused Linux oracles passed; #122 had worse visual
confirmation than the single cross model. Do not promote from this
mathematical check. No main/default changes.
