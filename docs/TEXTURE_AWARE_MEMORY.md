# Texture-aware material memory — experimental

This optional component extends #98's mesh transfer without modifying
the original renderer, transfer descriptor, or default dispatch. It
uses the existing inverse HDR material response and stable object/face
identity to reconstruct texture color from explicitly admitted historical
observations. It is mathematical reconstruction, not a new neural
texture generator. Candidate images and history may contain errors.

## Historical texture queries

Collect only valid albedo observations from strictly earlier frames
within a normalized material-space radius and horizon. The bank never
contains reconstructed outputs. Require identical object and face.
The nearest anchor minimizes squared material-space distance; exact
ties choose the latest linear observation index.

The available policies are:
- 0: preserve all candidate bytes.
- 1: the existing distance/age weighted material mean.
- 2: the nearest admissible historical albedo.
- 3: nearest-anchored adaptive-radius filtering, including a compact
  chromatic kernel to avoid averaging across sharp historical colors.
- 4: candidate-guided selection. Recover candidate albedo by the same
  monotone inverse as history; refuse non-invertible candidate channels.
  Reject observations whose mean squared albedo difference from the
  candidate exceeds the threshold squared. Rank remaining anchors by
  normalized spatial plus normalized chromatic distance. Filter within
  both candidate and anchor chromatic thresholds; apply policy 3.
  If there is no qualified anchor, preserve candidate.
- 5: exploratory variance dispatch. Use policy 1 if the broad weighted
  albedo variance is at most one quarter of the chromatic threshold
  squared; otherwise use policy 4, including its abstention.

Policy 3 radius is min(R,max(R/4,2*nearest_distance+1e-6)).
Its weight is (1-distance_squared/radius_squared) *
(1-color_distance_squared/threshold_squared) / frame_age, with
zero weight outside either compact support. Color distance is mean
squared RGB albedo difference. Policy 4 uses its selected anchor
rather than the spatial nearest. Policy 5 is heuristic and not learned.

Each recovered material estimate is relit through the current pixel's
quadratic HDR transfer curve, blended with the candidate in linear HDR,
then encoded by the same gamma-2 Reinhard display mapping. Partial blends
refuse saturated candidate channels; zero blend, unobserved history,
noneligible pixels and background remain exact input bytes.
The supplied material descriptor still needs valid known geometry,
roughness, metalness, illumination and exposure. RGB8 inversion is
lossy. Candidate-guided selection can preserve wrong detail when a
candidate is itself wrong. No guarantee of perceptual correctness,
temporal smoothness or high-frequency texture recovery.

## Workflow

Use the mesh-transfer descriptor and input masks from #98.
Alternatively, create a small analytic fixture using NEX itself:
    nex run /path/to/NEX/tools/creator_texture_fixture.nex 4 3

Family and variant are 0..5; family 0 constant, 1 affine,
2 checker, 3 sinusoidal stripes, 4 hard rings, 5 smooth crossed waves.
The fixture exports mesh-transfer.json, candidate/observed/eligible
PNGs and separate target PNGs for evaluation only. Restoration never
reads targets. Keep observation admission explicit.

Copy examples/creator/texture-policy.json as texture-policy.json.
Fields: radius_q1000 10..2000, horizon 1..7, blend_q1000 0..1000,
method 0..5, threshold_q1000 1..1000. The example is a reproducible
policy, not a recommended default. Inherited descriptor bounds are
width/height 2..16, frames 1..8, at most 1024 pixels across the sequence.

    nex run /path/to/NEX/tools/creator_texture_memory.nex -1
    nex run /path/to/NEX/tools/creator_texture_memory.nex 0

Mode -1 evaluates without writing; 0 exports all frames; positive
N writes frame N-1 only. Outputs: restored frame_NNN.png and
RGB24 diagnostic maps source (historical index+1), support (positive
weight sample count), variance (albedo variance times 1e6),
radius (effective radius times 1000, nearest distance for method 2),
method (actual selected policy, 0 when no reconstruction).
Source is the chosen anchor, not a complete list of contributors.
Candidate images remain separate. Writes are not atomic; use a fresh
trusted directory.

Do not promote any method based on a single synthetic study. The
held family study and real mesh sensitivity study intentionally retain
negative results. See TEXTURE_AWARE_MEMORY_EVIDENCE.md.
