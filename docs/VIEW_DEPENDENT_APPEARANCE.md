# View-dependent appearance memory — experimental

An opt-in extension of PR #94. The NEX component reconstructs material
appearance from strictly earlier observations, using caller-provided
3D material-local coordinates, stable identity, diffuse gain and
achromatic additive specular contribution. The simple known radiance
model is C = gain * albedo + specular. It is not inverse rendering
of arbitrary photographs and does not estimate unknown lighting.

Observations are decoded from RGB8 using gamma 2, not calibrated sRGB.
Recover albedo by subtracting the supplied specular term and dividing
by gain. Reject gain below .2, near-saturated channels >= .995, and
colors incompatible with the model beyond .002 tolerance. Select same-ID
samples from strictly earlier frames within a material-space radius.
Their weights are (1-distance_squared/radius_squared)*gain/age.
Average recovered albedo; relight with the current sample's supplied
gain and specular. This assumes stable diffuse material and a correct
lighting model. Shadows, colored highlights, multiple scattering,
transparent materials, unknown exposure and inaccurate charts are
not solved by this estimator.

Modes: 0 original; 1 raw RGB from nearest admissible observation
(ties latest index); 2 weighted albedo estimate, relit;
3 same estimate with confidence-dependent blending. Confidence is
min(1,total_weight/2)*(1-nearest_distance_squared/radius_squared)/
(1+20*mean_weighted_color_variance). It is a heuristic, not a
probability or learned confidence. It is too conservative on the
clean synthetic benchmark; no automatic superiority is claimed.

Use a fresh job directory. Supply appearance-memory.json:
frames 1..8, height/width 2..16, total samples <=1024, flat ids
(0..254), chart_q1000 (three components per sample, -1000..1000),
gain_q1000 (100..1000), spec_q1000 (0..500), method 0..3,
radius_q1000 10..2000, horizon 1..7, blend_q1000 0..1000.
Supply aligned candidate_NNN.png and binary observed_NNN.png and
eligible_NNN.png. Masks must be disjoint. Only explicitly admitted
observations are used; reconstructed output never becomes memory.

    nex run /path/to/NEX/tools/creator_appearance_memory.nex -1
    nex run /path/to/NEX/tools/creator_appearance_memory.nex 0

Mode -1 evaluates without writing; mode 0 exports all; positive N
exports only frame N-1. frame_NNN.png contains restored RGB8;
source and support PNGs encode RGB24 nearest historical index+1
and admissible support count (0 unavailable). Confidence is
quantized to replicated 0..255 bytes and age to replicated frame
distance. The source is a nearest anchor, not the complete weighted
sample set. Outputs may overwrite prior output files, and writes
are not atomic. Candidate images remain separate.

## Synthetic perspective fixture

creator_ra_demo.nex SIDE VARIANT constructs five perspective frames
of two rotating textured spheres, moving camera and directional light,
with analytic nearest-surface visibility and local material coordinates.
SIDE 4..14, VARIANT -1/0/1. The fixture uses clean observations from
frames 0 and 2, deliberately perturbed candidate colors elsewhere on
selected objects. Analytic target images are for evaluation only; the
memory tool never reads them. No neural synthesis, model training or
commercial generator is involved in this fixture. The existing hosted
NEX executable is still required.

See VIEW_DEPENDENT_APPEARANCE_EVIDENCE.md for actual results and limits.
