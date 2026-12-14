# Causal material chart reprojection (experimental)

This opt-in pipeline connects the existing calibrated mesh-transfer
renderer to multichart material learning, residual fitting and optional
joint seam optimization. It is not a neural video generator. It assumes
trusted object/face identities, stable object-local coordinates, supplied
chart projections and known per-hit HDR transfer curves. It does not
infer tracking, visibility, scene cuts, topology or unknown lighting.

## Inputs

Use the mesh-transfer.json descriptor and candidate_NNN.png,
observed_NNN.png, eligible_NNN.png from the existing #98 interface.
Dimensions are bounded to 2..16 per axis, 1..8 frames, at most 1024
pixels total. The current descriptor determines the visible object
and face at each pixel. Observed and eligible masks are disjoint.

Supply patch-chart-map.json in the format emitted by #104:

    {"schema":"nex-material-chart-map/1","before_frame":1,"horizon":1,
     "charts":[[1,1,0],[1,2,1]],"sample_sources":[1,2,3,4,5,6,7,8]}

Chart entries are object ID, face ID, projection (0 XY, 1 XZ, 2 YZ).
Source indices are one-based flattened descriptor pixels. Sources
must lie within [max(0,before_frame-horizon),before_frame) in zero-based
frame coordinates, be globally distinct, and be grouped by chart
in increasing chart and within-chart index order. Each chart needs
at least one source. Each source must match its mapped identity,
be explicitly observed (not eligible), and pass all three HDR
inverse checks. The map may choose a subset of the historical
observations. This validates consistency, not authenticity.

The learner rebuilds q1000 coordinates, q1000 recovered albedo
and reciprocal-age weights directly from the admitted sources;
it does not load an externally fitted checkpoint or future targets.
It fits a pyramid using #106, optionally applies the joint adaptive
seam solver of #108, and keeps that model frozen for the entire
reconstruction interval. Seam correspondences are externally supplied
trusted geometry, not inferred from observed or target colors.
No restored pixel is fed back into the training bank.

Copy examples/creator/causal-chart-policy.json. Fields:

- end_frame: exclusive zero-based cut boundary, greater than
  before_frame and at most the number of frames.
- radius_q1000: strict Euclidean 3-D local radius (10..2000).
- min_neighbors: minimum admitted historical anchors (1..1024).
- min_mass_q1000, min_count, max_variance_q1000000: #104 grid gates.
- blend_q1000: 0..1000; 0 preserves exact candidate bytes; 1000
  replaces supported pixels without using their candidate RGB.
- fallback: 0 finest only, 1 finest admitted.
- coarse: 2..4; levels: 2..3.
- residual_steps: 0..32; residual_rate_q1000: 1..1000.
- seam_steps: 0..32; seam_rate_q1000: 1..1000;
  seam_strength_q1000: 0..16000. If both steps and strength are
  positive, material-seams.json is required. This optimizer uses
  the adaptive selection rule regardless of the final render policy.

## Reprojection and abstention

Only eligible pixels in [before_frame,end_frame) may be restored.
The visible identity must map to a chart. At least min_neighbors
historical samples of the exact same object and face must lie
strictly inside the 3-D radius; this limits leakage from coincident
2-D projections but does not prove geometric or texture correctness.
Nearest anchor ties use first source order. Projection and support
gates select the material value, then the current pixel's HDR response
relights the recovered RGB. A negative predicted response refuses
the whole pixel. Partial blending refuses a saturated candidate
channel and blends in linear HDR before display mapping. Full
replacement does not use candidate RGB for admitted pixels.
All refusals and all other frames preserve the original bytes.

    nex run /path/to/NEX/tools/creator_material_causal_chart.nex -1
    nex run /path/to/NEX/tools/creator_material_causal_chart.nex 0
    nex run /path/to/NEX/tools/creator_material_causal_chart.nex 3

Mode -1 preflights the complete job without writing. Mode 0 writes
all frames plus causal-chart-samples.json, causal-chart-pyramid.json,
causal-chart-report.json. Mode 1..frames writes only the six PNGs
of the specified one-based preview frame, without metadata files.
All modes recompute from the same historical inputs; not a streaming
state machine. Multiple successful writes are not atomic.

Output prefixes: chart-frame_, chart-reason_, chart-id_, chart-level_,
chart-source_, chart-support_. Diagnostics are packed RGB24 integers,
not display color masks. Chart/level/source/support are zero unless
a pixel was restored. Source is an anchor for locality, not a claim
that this single sample generated the prediction.

Reason codes: 0 ineligible, 1 outside interval, 2 background/unmapped
face, 3 insufficient 3-D neighbors, 4 no numerical grid support,
5 saturated partial blend, 6 restored, 7 zero blend, 8 negative
target response. Report contains nine reason counts per frame,
historical sample count, boundaries and active seam counts.

## Verification

    sh build.sh
    python3 -Bu tests/material_causal_chart_check.py /absolute/path/to/nex
    python3 -Bu tests/material_causal_chart_mesh_check.py /absolute/path/to/nex

Optional --route run or --route interpret. First test uses 4 frames,
two differently projected faces, a hidden frame, reappearance,
wrong face, background, projection collision, relighting and a cut.
Independent Python oracle reconstructs samples, coefficients,
coverage, all 24 PNGs per route, and reason counts. Controls include
zero blend, strict resolution, saturated partial blend, negative
response, optional seams, invalid provenance, preview, future
mutations and target RGB independence at full replacement.

Second test uses actual 12x12 calibrated mesh rendering across four
frames with known constant materials. It derives the historical
source map from the first three frames, removes the original mesh
and target PNG files before inference, and scores only afterward.
It requires exact diagnostics, exact preservation on refusals,
RGB within one code value of the independent oracle (new test
contract), identical outputs across routes, and reports supported
and all-eligible SSE separately. No assumed improvement threshold.

A separate JavaScript arithmetic check on the first synthetic fixture
reproduced 8 historical samples, 5/8 eligible pixels restored on
reappearance (three finest, two fallback), one 3-D locality refusal,
two unmapped/background refusals, and no restoration during complete
occlusion or after the cut. Against the known synthetic target on
those same five supported pixels, RGB8 SSE was 61895 -> 4. This is
an arithmetic fixture check, not an executed NEX result, real-scene
benchmark or general quality claim.

Clean NEX runtime build and both focused suites are pending, along
with physical M4, native VM and full stack conformance. No changes
to main, defaults, existing golden references or tolerances.
