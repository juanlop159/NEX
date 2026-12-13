# Learned appearance confidence — experimental

Extends #95 with an optional, small learned scalar blending gate. The
gate decides how much to blend a relit historical material estimate into
a candidate RGB sample. It is not a full neural renderer, calibrated
probability, learned geometry estimator, or text-to-video model.

The eight features are a bias, parent heuristic confidence, bounded
support count, normalized age, bounded albedo variance, supplied
diffuse gain, mean absolute candidate/relit RGB disagreement and its
bounded squared value. A linear projection followed by a bounded
softsign maps to alpha in [0,1]. All eight parameters are optimized
by analytic gradients of actual linear RGB reconstruction MSE, with
deterministic full-batch gradient descent. Learning rate 40 is specific
to this small normalized synthetic objective.

Training uses six five-frame 6x6 analytic sphere sequences, with
distinct candidate perturbation, observation corruption and lighting
gain misspecification schedules. Six held sequences use different
variants, deterministic perturbation phases and strengths. Only
eligible samples with admitted historical support enter the loss
(119 training and 118 held samples). Thus reported MSE does not cover
all pixels or all missing-history cases. This is one synthetic scene
family, not a generalization benchmark across real-world content.

Comparison includes candidate-only, fixed 50%, full relighting, parent
heuristic, and a scalar blend fitted on training data only. The learned
gate nearly ties the fitted scalar on held sequences; it must remain
opt-in. Do not infer a meaningful advantage from the small difference.

nrc_apply accepts candidate RGB, identity, material charts, supplied
lighting descriptors, observation and eligibility masks, weights, radius,
horizon and blend cap. It does not receive evaluation target pixels.
It preserves unsupported and noneligible samples and never admits
its output into memory. Alpha is a blending coefficient, not a
probability of correctness. The checkpoint schema stores eight
parameters and update count, not target data. Load trusted files only.

Reproduce in a fresh directory using verified NEX:

    nex run /path/to/NEX/tools/creator_rc_probe.nex 128
    nex run /path/to/NEX/tools/creator_rc_constant.nex
    nex run /path/to/NEX/tools/creator_rc_train.nex 0 128
    nex run /path/to/NEX/tools/creator_rc_apply_probe.nex 0 1000

The final command generates a separate synthetic deployment fixture
and emits candidate, restored and alpha PNGs. Mode -1 evaluates without
writing. The general nrc_apply library can be called directly with
caller arrays; a general external-image CLI, automatic lighting
estimation and mesh renderer adapter are not implemented in this block.

See LEARNED_APPEARANCE_CONFIDENCE_EVIDENCE.md for measured limitations.
