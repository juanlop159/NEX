# Annotated identity and reappearance research

This opt-in extension of #142 provides supervised correspondence losses.
It does not discover identities, estimate optical flow, track arbitrary
characters, recover hidden geometry, or establish real-world video quality.
It uses target annotations only after free generation; the sampler never
receives target frames or correspondence coordinates.

## Correspondence representation

For each annotated clip, flatten K tracks of F integers in track-major
order. Each entry is a frame-local pixel index y*width+x, or -1 when
that point is not visible. A track represents the same material point
through time. It is not a bounding box or an entire character. Require
at least two tracks, each with two visible observations separated by
a gap, at least one simultaneous visible pair, valid integral indices
and no collisions in a frame. The kernel is bounded to 64 frames,
32 tracks and 1,048,576 RGB components. Native training additionally
inherits the small clip limits of the experimental paired model.

For E=P-T at visible corresponding coordinates, compute three separately
normalized RGB squared losses:

- appearance: E at all visible samples;
- reappearance: difference of E between consecutive visible observations
  separated by at least one hidden frame;
- contrast: difference of E between different visible tracks in a frame.

The latter compares target-relative appearance differences, rather than
artificially forcing every point to have a different color. All gradients
are exact sparse transpose stencils. The report includes observation,
gap and simultaneous-pair counts and mean squared target contrast.
Training refuses zero aggregate target contrast in either clip.
This is not sufficient to establish that every possible identity is
visually distinguishable.

Hidden points have no direct identity gradient. A ghost appearing on
an occluder can have zero identity loss, so full-frame reconstruction
and motion objectives are retained. The new guard rejects worsening
of any of the three aggregate identity metrics in either paired clip,
in addition to the existing RGB and motion guards; it is not a
per-character or semantic promotion guarantee.

## Native training

The extra objective uses the same frozen decoder and exact Euler/Heun
trajectory adjoints as the motion training branch. The first version
performs a second rollout per clip rather than modifying the parent
implementation. It adds compute cost. All identity weights zero
delegates to the previous motion objective/gradient exactly.

The experimental input is a two-clip token-training.json and a separate
identity-tracks.json, with arrays a and b aligned with the two RGB targets:

    {"schema":"nex-identity-tracks/1","a":[0,-1,-1,3,7,-1,4,0],"b":[0,-1,-1,3,7,-1,4,0]}

For 4-frame 4x2 targets this contains two tracks per clip. Annotations
must actually correspond to visible target points, which the geometry
validator cannot establish by itself.

    nex run tools/creator_identity_rollout_gradient.nex 211 2 1 750 1000 500 700 1250 500 750 1250
    nex run tools/creator_identity_train.nex -1 211 1 1 750 1000 500 700 1250 500 750 1250 1 25 1

Training arguments: mode (-1 dry run, 0 save), seed, steps, method,
spatial, temporal, pair, curvature, mixed, appearance, reappearance,
contrast, updates, rate, repeats. Weights and rate use q1000.
Mode 0 writes isolated identity-factorized-flow.json and
identity-training.json. History is full joint objective, 19 existing
motion history entries, then three identity losses. Zero accepted
rate means weights are unchanged. No automatic promotion.

## Verification and limits

    python3 -Bu tests/neural_identity_correspondence_check.py /absolute/nex
    python3 -Bu tests/neural_identity_rollout_check.py /absolute/nex

Independent oracle, finite differences, swap-after-gap control,
masked ghost control, invalid indices, duplicate visibility, zero
weight identity, sampled Transformer parameter derivatives, strict
guarded training and read-only parent data. Both run and interpret
are required at the exact candidate SHA. No reference tolerances
or default runtime changes.

Author-side mathematical experiment (not NEX runtime): independent
NumPy sparse-matrix representation on 96 RGB components, weights
0.5/0.75/1.25, central difference step 1e-5. Counts [5,2,2],
maximum absolute derivative error 6.246114736541131e-13.
Swapping appearances after the gap gave [0.51666667,0.64583333,2.58333333];
matching targets and the hidden-only ghost both yielded zero on the
identity-specific terms. The latter explicitly shows why those terms
cannot replace dense reconstruction. Native execution and held-out
learned identity evidence remain pending. No image or video quality
claim follows from this constructed control.
