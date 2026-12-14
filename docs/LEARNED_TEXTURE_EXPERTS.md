# Learned texture expert mixtures — experimental

This optional component extends #100 without changing its defaults.
The three experts are candidate RGB, full broad material restoration
(policy 1), and full candidate-guided restoration (policy 4).
An unsupported expert returns the candidate. Both memory experts use
radius .45, horizon 4, chromatic threshold .18. They retain the
parent causal same-object/face observation contract. Geometry and
lighting descriptors must be supplied; no automatic scene inference.

Nine bounded features: bias, broad albedo variance times 20 capped
at one, broad support / 8 capped at one, guided availability, guided
support / 8 capped at one, mean absolute normalized display RGB
differences candidate/mean, candidate/guided, mean/guided, and
variance times candidate/mean disagreement. A 3x9 linear projection
and stable softmax produce three nonnegative shared RGB weights
summing to one. The 27 parameters are fitted by analytic gradients
of normalized display RGB MSE, full-batch descent from zero, rate
100. These are blending coefficients, not probabilities of correctness.
The final convex mixture is in display RGB, not HDR; this is an
explicit experimental difference from parent HDR interpolation.

The constant control solves the two-variable least-squares problem
over the simplex interior and three edges (including endpoints),
using a small numerical degeneracy guard. This is fitted only on
training rows, with no held-target access. The learned gate does
not take a target image or a training fixture at inference.

The analytic dataset uses 18 sequences with phases 0..2 for
training, 18 phases 3..5 for held evaluation, six texture families.
Each row contains nine features, nine expert display values and
three target values. All eligible samples are included. No pretrained
weights, external ML package or remote generator is required by NEX.

Optional renderer-domain training uses a trusted copy of the
existing mesh-transfer example as mesh-training.json. Variants
0..5 train at 8/10px; 6..9 evaluate at 12/14px; each has four frames.
The variants change material, texture scale, camera, light colors and
candidate/history noise. Geometry is still the same two-object family.
Mixed mode repeats complete mesh training rows by the nearest
integer ratio of analytic/mesh rows, bounded 1..16, to balance domains.
No repeated row is a new independent sample. These remain tiny
procedural corruption studies, not natural imagery or semantic synthesis.

## Reproducible use

In a fresh directory with the verified NEX executable:

    nex run /path/to/NEX/tools/creator_texture_gate_train.nex -1 128
    nex run /path/to/NEX/tools/creator_texture_gate_train.nex 0 128
    nex run /path/to/NEX/tools/creator_texture_gate_bench.nex 128

Mode -1 validates without writing. Mode 0 writes texture-gate.json
with schema, update count, 27 weights and 3 fitted constants.
The latter must sum to one. Trusted local checkpoints only.

For the three domain alternatives copy examples/creator/mesh-transfer.json
to mesh-training.json, then run creator_texture_gate_domain.nex MODE 32
where MODE 0 analytic, 1 mesh, 2 mixed. This is a training and evaluation
tool, not inference. It writes texture-domain-weights.json, which can
be copied to texture-gate.json for deployment; preserve prior weights.

Supply the #98 descriptor and aligned candidate/observed/eligible
PNGs. Run creator_texture_gate.nex MODE METHOD, with MODE -1 no-write
preflight, 0 all frames, positive N preview N-1; METHOD 0 fitted
constant, 1 learned. Output frame_NNN.png, mixture_NNN.png (three
weights individually quantized to bytes, not necessarily summing
to 255), mean-source_NNN.png and guided-source_NNN.png RGB24.
Protected and unsupported pixels remain exact. Historical source
maps identify the experts' anchor samples, not all contributors.
Never admit reconstructed pixels automatically into history.
The current implementation runs both experts separately; performance
optimization and bank sharing are future work.

Both methods are opt-in. See LEARNED_TEXTURE_EXPERTS_EVIDENCE.md for
the cross-domain counterexamples and the precise validation scope.
