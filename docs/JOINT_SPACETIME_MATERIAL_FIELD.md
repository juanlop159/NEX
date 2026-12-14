# Joint spatial-temporal material field (experimental)

The pointwise temporal trend in #113 requires a nearby sample at
each historical time. This branch fits a spatial field whose
coefficients evolve in time. It can interpolate a changing material
at a locally supported location with no exact previous sample.
It is not a neural video generator, an optical-flow estimator or
a source of new object geometry. It requires the same trusted
mesh-transfer descriptor, chart identities, observed/eligible
masks and calibrated HDR responses as #111 and #113.

## Learned field and guard

Use the causal/online inputs and joint-spacetime-policy.json from
examples/creator. Only source indices in each frozen pre-frame
online snapshot are admitted, restricted to the same chart and
last lookback frames. No restored colors, current observations
or future targets are learned. Fit per chart and frame (once,
not per pixel). Spatial basis B = [1,x,y,x*y]. Dynamic basis
[B, ((frame-latest)/7)*B], eight coefficients per channel.
Solve one regularized normal matrix with Cholesky and three
RGB right-hand sides; regularize all but the intercept by
ridge times number of rows. These are learned linear coefficients,
not a latent neural representation. The chart's dropped 3D axis
is not a feature; local support uses all three coordinates.

Every retained frame with observations must have at least
min_points_frame points and a full-rank unregularized 4-feature
spatial design (Cholesky pivot >1e-12). Require min_frames distinct
historical frames, and last chart observation within max_gap.
Hold out the entire latest historical frame. Train dynamic
coefficients on older samples and a static spatial persistence
field on the immediately preceding observed frame. Every held
point must have min_local_frames earlier frames with a sample
within the strict 3D radius. Both predicted albedos must remain
in [0,1], dynamic slope and max held channel error bounded.
Accept only if dynamic held per-channel MSE beats persistence
strictly by more than min_mse_gain_q1000000. Refit dynamic on
all retained rows and static anchor on latest frame only.

At inference require upstream restored status 6 or opt-in
grid-gap status 4. Check target 3D locality across distinct
historical frames, nearest recent source age, dynamic RGB
range, slope, difference from latest static field and current
HDR response. Use most recent nearby source, nearest within
that frame (first source order breaks ties). No new material
identities or unsupported geometry. Zero gain preserves exact
upstream output. Partial gain blends linear HDR, refuses
saturated base channel. Negative response rejects whole pixel.
Require upstream blend 1000 for nonzero gain. Online seam
adjustment remains disabled as before.

Policy fields:
- gain_q1000 0..1000; radius_q1000 1..2000; lookback 3..7;
- min_frames 3..lookback; min_points_frame 4..128;
- ridge_q1000000 1..1000000; max_gap 1..lookback;
- max_validation_error_q1000 0..1000; min_mse_gain_q1000000 0..1000000;
- max_delta_q1000 1..1000; max_slope_q1000 1..1000 per frame;
- allow_gap 0/1; min_local_frames 2..min_frames.

    nex run /path/to/NEX/tools/creator_material_joint_spacetime.nex 0

Mode -1 preflight, 0 all seven PNG passes/report, 1..frames
selected one-based frame, no metadata. Prefixes joint-frame_,
joint-reason_, joint-source_, joint-local_, joint-validation-count_,
joint-validation-base_, joint-validation-fit_. All diagnostics
are RGB24 packed integers; validation metrics are per-channel
MSE q1000000 (not total SSE) and therefore bounded for valid
predictions. Unavailable diagnostics are zero. Source is a
locality witness, not a unique contribution. Report contains
11 status counts per frame, per-chart model status in frame
order and the nested online audit report. Status codes:
0 not considered; 1 gain disabled; 2 insufficient frames;
3 rank/count/fit refusal; 4 stale; 5 insufficient local frames;
6 held comparison or bound refusal; 7 accepted on supported
upstream domain; 8 accepted grid-gap forecast; 9 pixel bound
refusal; 10 HDR refusal.

## Four-way offline evaluation

Run online, point trend and joint tools before supplying
truth_NNN.png. Then:

    nex run /path/to/NEX/tools/creator_material_joint_spacetime_eval.nex 0 1 5 200 1500 200

Arguments: mode, begin/end zero-based interval (end exclusive),
point provenance radius, joint provenance radius, temporal match
radius, all radii q1000. Validate candidate preservation,
prediction abstention, accepted source observation, identity,
time and locality. This does not authenticate file provenance
or independently verify snapshot membership (focused test does).
Image metrics cover all eligible pixels. Change metrics compare
true vs predicted consecutive-frame RGB changes at matched local
positions within interval; not an optical-flow metric. Nearest
match can be many-to-one. Report aggregate and per-frame blocks,
25 integers each: all, common, joint only, point only, neither;
each group [count, candidate SSE, online SSE, point SSE, joint
SSE]. For temporal groups a method counts as forecast if either
endpoint was forecast. MSE divides SSE by 3*count, undefined for
empty group. No truth files read by the inference tools.

## Evidence and verification

    sh build.sh
    python3 -Bu tests/material_joint_spacetime_check.py /absolute/path/to/nex
    python3 -Bu tests/material_joint_spacetime_eval_check.py /absolute/path/to/nex

Both accept --route run or interpret. The independent oracle
uses pivoted elimination, not NEX Cholesky. Fixture has four
charts: spatially varying linear changes, static, reversal,
degenerate spatial design. The test includes two unseen centers
(interpolation, not unconstrained synthesis), zero-gain parity,
staleness, narrower local radius, grid gap opt-in, partial gain,
future changes, preview and malformed-policy refusals. Separate
four-way evaluator uses truth only after inference. The opt-in
material_research_suite.py --parents covers 17 suites including
these two; no default CI registry change.

An independent JS arithmetic prototype without ridge (not NEX
execution) on the 4-corner fixture yielded held per-channel MSE
0.00219533 persistence vs 0.00007933 dynamic for the changing
chart; static 0 vs 0 (refuse); reversal 0.00631458 vs 0.01436842
(refuse). Forecast RGB8 SSE 2 per frame for four points including
a center; actual ridge-fitted runtime results may differ.
Clean NEX execution, physical M4, native VM and integration
remain pending. No general visual-quality claim. No default,
main, existing golden or tolerance changes.
