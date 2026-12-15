# Shared-state semantic anchor and strict alignment evidence

The #124 focused tests passed, but the candidate lost to swapped
captions on confirmation and quantized selection kept neutral.
This opt-in branch investigates a training signal that makes the
caption the only differing input at a shared intermediate latent state.
No model is promoted; the original #124 paths are preserved.

## Shared teacher states

For each paired bank row, encode both actual RGB targets with the
frozen codec. Let their patch latents be A and B, and N be the common
initial noise. For t in {0.25,0.5}, define

    S_t = (1-t)*N + t*(A+B)/2
    E_c = S_t + (1-t)*velocity(S_t,t,c)

Both captions see the identical S_t, geometry, time and noise.
Decode E_a and E_b continuously, then apply the existing paired
objective (#124): average individual RGB/spatial/temporal losses
plus weighted loss on the difference between both decoded clips.
This supervises the visual difference actually requested by each
caption. S_t uses target information, so these anchors are teacher
diagnostics, NOT a generative benchmark or inference input.
The fixed latent state, codec and prior do not update.
Endpoint reverse mode scales the frozen decoder's latent-input
gradient by 1-t, then computes the full Transformer weight VJP.
There is no need to propagate a frozen-prior input Jacobian for
these fixed states; free rollout retains its full discrete adjoint.

Joint training minimizes free rollout loss plus anchor_weight times
the mean teacher loss. Both gradients are summed. Optional strict
guard applies per target and pair in both domains, not just averaged
metrics. Backtracking may legitimately refuse all updates.
Weight zero has exact free-trajectory gradient and metric identity.
Only the stack weights change; the visual parent, codec, CLIP and
existing cached generation remain frozen.

    nex run tools/creator_semantic_anchor_gradient.nex 211 2 1 750 1000 500 750
    nex run tools/creator_semantic_anchor_train.nex 0 211 1 1 750 1000 500 750 1 25 1 1 0
    nex run tools/creator_semantic_anchor_eval.nex 0 1 9182 1 1 750 1000 500 750

Same arguments as #124 with anchor weight q1000 (0..4000)
inserted after pair weight. Gradient uses seed, steps, method and
four weights. Train mode -1/0, seed, steps 1..8, sampler 0/1,
four weights, updates 0..16, max-coordinate rate q1000 1..100,
repeats 1..2, guard 0/1, per-metric increase budget q1000000.
Output anchor-factorized-flow.json and semantic-anchor-training.json.
History rows contain 27 entries: total joint objective, 13 free
metrics and 13 anchor metrics in the same ordering as #124.
Eval mode, split 1 held/2 confirmation, seed, steps, sampler, four
weights. Reports free neutral/prior/fit/swapped and teacher
neutral/prior/fit/swapped separately, strict guard flags for each
domain, and joint diagnostic totals. Never choose a model based
on teacher loss alone. Use the existing cached generation tool
with the selected checkpoint in a fresh directory, without targets.

## Strict alignment selection (RGB8, free generation only)

    nex run tools/creator_paired_alignment_calibrate.nex 0 9182 1 0 750 1000 500
    nex run tools/creator_paired_alignment_confirm.nex 0 311 1 0 750 1000 500 250

These new commands use the same calibration and confirmation inputs
and policy as #124, but an additional counterfactual requirement:
matched text must strictly improve total objective against swapped
text for EVERY pair/noise draw and in aggregate; matched must not
worsen any guarded RGB, edge, temporal, seam, interior or pair
difference metric versus swapped. Nonzero gain also requires strict
improvement and metric guards relative to both original and neutral
references. Original fallback -1 requires alignment and improvement
over neutral; otherwise keep neutral (0). If the model ignores text
or swapped text wins, no positive choice. A failed confirmation
does not retune gain. A neutral choice necessarily has zero alignment
margin and is not eligible for promotion.

Calibration rows: [gain_q1000, neutral_guard, prior_guard,
alignment_guard, mean_margin, min_margin, 13 matched metrics,
13 swapped metrics]. Confirmation reports alignment array
[guard_pass, mean_margin, minimum_pair_margin, number_of_pairs].
Positive numerical guards on tiny data are not semantic/perceptual
certification. Never claim quality solely from a synthetic control.

## Two-phase provenance audit (optional host QA, not NEX runtime)

Use a directory with factorized-flow.json, candidate checkpoint,
token-training.json, token-heldout.json, token-calibration.json
and separately token-confirmation.json. Training, held, calibration
and confirmation targets must be disjoint. Audit script computes
actual SHA-256 of input bytes, executable and NEX source snapshot,
canonical RGB clip hashes (including geometry, ignoring captions
and row order), and context overlap counts. It refuses exact target
reuse, changed model/split bytes, changed runtime/source identity,
different policy, duplicate seed or changed manifest digest.
The calibration phase does NOT read confirmation. Each subprocess
sees only the appropriate scoring split and two frozen models.
Outputs are write-once files; recording the calibration manifest
digest independently is essential (unsigned manifests are not
cryptographic authentication). Raw hashes do not establish that
weights or datasets are legitimate or that near-duplicate scenes,
edited frames or underlying semantic sources are independent.
Same context across different clips is reported, not forbidden.

    python3 -Bu tests/paired_promotion_audit.py calibrate /absolute/nex /data manifest.json --route run --seed 9182 --candidate /data/anchor-factorized-flow.json
    python3 -Bu tests/paired_promotion_audit.py confirm /absolute/nex /data manifest.json --route run --seed 311 --candidate /data/anchor-factorized-flow.json --calibration-sha256 RECORDED_DIGEST --output confirmation.json

Record manifest_sha256 printed by first command. The second command
accepts no policy overrides. Both phases use actual NEX scoring;
Python is an optional host-side audit, not an inference dependency.
Separate manifest per route. Candidate eligibility additionally requires
positive gain, both reference guards, strict per-pair alignment and
strict improvement versus both references on untouched confirmation.
Eligibility is only numerical, not permission to merge or deploy.
No automatic promotion.

## Verification

    python3 -Bu tests/neural_semantic_anchor_check.py /absolute/nex
    python3 -Bu tests/neural_paired_positive_calibration_check.py /absolute/nex
    python3 -Bu tests/neural_paired_alignment_calibration_check.py /absolute/nex
    python3 -Bu tests/neural_paired_promotion_audit_check.py /absolute/nex

The anchor oracle checks separate objectives, zero-weight identity,
sampled finite differences, guarded updates and held diagnostics.
A constructed saturation fixture has zero base velocity, text
value +1 or -1, readout amplitude 8, decoder amplitude 2. Gain
0.25 shifts the latent by +2 or -2, mapping every bounded initial
noise sample to the intended saturated RGB. It must select 250
and produce zero chosen objective on different geometry/seed.
The inverted readout must fail alignment even if manually forced;
neutral must give zero margin. These are deliberate functional
controls, not learned semantics. The host audit tests exact
manifest binding, changed model/split refusal, reordered target
reuse, different seed, write-once outputs and positive selection.
The opt-in audit runner now includes 26 suites with --parents.

Actual local simplified mathematical verification (not NEX):
15 trainable velocity weights, nonlinear frozen decoder, two
captions and two fixed anchors, two 4x4 frames, manually derived
paired RGB/edge/change gradient vs PyTorch float64 autograd:
objective 1.1827484292744952, maximum absolute gradient difference
2.7755575615628914e-17. This is not the full Transformer runtime.
Actual focused NEX execution, real trained codecs/model weights,
M4, VM native and full CI are pending. No existing default, main,
golden or tolerance changes.
