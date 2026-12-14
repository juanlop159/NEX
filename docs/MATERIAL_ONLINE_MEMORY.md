# Online chart memory (experimental)

This branch extends #109 with bounded, causal updates to a material
memory. It reuses calibrated mesh-transfer descriptors, supplied chart
identities/projections, inverse HDR and the residual pyramid. It is
not autonomous geometry inference, learned optical flow, neural
video generation or a general change detector.

## Input and policies

Use mesh-transfer.json, candidate_NNN.png, observed_NNN.png,
eligible_NNN.png, patch-chart-map.json and causal-chart-policy.json
as in #109. The chart map defines the initial trusted historical
source indices and initial frame boundary. Observed and eligible
masks are disjoint. Current-frame observations are externally
marked trusted; predicted pixels are never observations. The
exclusive end_frame remains a hard scene-cut boundary; a new
scene requires a separate job and new trusted seed. No automatic
identity reuse across cuts.

For online updates set seam_steps or seam_strength_q1000 to zero.
Both being positive is refused before writing: #108 was found
to damage near-boundary texture details even while improving seam
error. This online branch does not silently promote that solver.

Supply online-chart-policy.json (see examples/creator):

- learn: 0 or 1. With 0, the first six raster passes and final
  pyramid are the exact frozen #109 baseline for the same inputs
  and non-seam settings.
- cap_per_chart: 1..128 retained samples per chart, including
  the seed. Seed counts above the cap are refused.
- max_add_per_chart_frame: 1..128 accepted changes per chart.
- consistency_radius_q1000: 1..2000, strict Euclidean local 3-D
  radius for comparing observations, distinct from render radius.
- max_delta_q1000: 0..1000 maximum quantized difference per RGB
  albedo channel from the nearest admitted historical anchor.
- admit_novel: 0 or 1. New regions with no nearby anchor are
  admitted only if enabled and within capacity. This is opt-in
  because trusted labels and geometry can still be wrong.
- replace_nearest: 0 or 1. At capacity, an otherwise consistent
  new observation may replace its nearest historical anchor if
  that anchor remains a member. Novel regions never evict unrelated
  existing observations.

## Causality and state transition

The seed is reconstructed from the validated historical pixels,
not from a mutable external model. Each active frame first renders
using the immutable model and source indices available before the
frame. Then observations in raster order are classified against
the pre-frame membership and inverse HDR albedo. The nearest anchor
uses first source order on equal distance. Inconsistent/invalid
observations are quarantined (not automatically learned), and
earlier accepted same-frame nearby observations can veto a later
contradictory admission. This extra check cannot affect current
frame predictions. Per-chart capacity and budgets are applied to
the staged membership. No same-frame observation is eligible for
restoration, and no generated pixel can become a source.

If the membership changes, rebuild the residual pyramid once at
the next frame boundary using all retained sources and #109
reciprocal-age weighting relative to that boundary. If nothing
changes, preserve the exact previous fit and weights. The memory
persists across complete occlusions; no observations or changes
are accepted after end_frame. The final fit may include observations
from the last active frame, but these never affect its output.
It is an audit artifact, not a resumable or authenticated stream
checkpoint. Membership replacement may reduce support elsewhere;
do not assume monotonic coverage. Consistency against nearby
samples is not sufficient to distinguish all illumination/model
errors or material changes. The admission order is deterministic
but not order-invariant. The entire descriptor and all PNG inputs
are validated/loaded; for otherwise valid inputs, only earlier
frames influence predictions.

    nex run /path/to/NEX/tools/creator_material_online_chart.nex -1
    nex run /path/to/NEX/tools/creator_material_online_chart.nex 0
    nex run /path/to/NEX/tools/creator_material_online_chart.nex 4

Mode -1 preflights without writing; 0 writes all eight passes,
final online-chart-samples.json, online-chart-pyramid.json and
online-chart-report.json; 1..frames writes only the selected
one-based frame passes, no metadata. Preview still computes the
whole job. Success writes multiple files and is not atomic.

The six original passes use online-frame_, online-reason_,
online-id_, online-level_, online-source_, online-support_ and
the #109 restoration reason codes. Additional packed RGB24
integer PNGs: online-update_ and online-evicted_ (one-based
removed source, 0 when none). Update codes:

0 not observed; 1 outside active interval; 2 unmapped/background;
3 inverse invalid; 4 conflict with historical anchor; 5 novelty
disabled; 6 consistent admitted; 7 novel admitted; 8 capacity
refused; 9 per-frame budget refused; 10 learning disabled;
11 consistent replacement; 12 conflict with an earlier accepted
observation from the same frame.

Report: initial and end boundaries, learn flag, number of fits
including seed, last fit boundary, memory sizes and ordered source
indices for every active pre-frame snapshot (empty outside the
interval), final source indices, 9 restoration and 13 update counts
per frame. Source images identify a locality anchor, not a unique
causal contribution to the fit.

## Offline comparison against the frozen baseline

Run #109 and the online tool without target images. Only afterward
supply truth_NNN.png for independent scoring:

    nex run /path/to/NEX/tools/creator_material_online_eval.nex 0

This evaluation-only tool loads candidate, frozen chart-frame_,
online-frame_, their reason passes, eligible masks and truth PNGs.
It rejects invalid reason codes and modifications to pixels not
reported restored. It does not authenticate the input files or
prove that an external tool did not use the truth. Output
online-chart-eval.json: aggregate followed by one 20-value group
per frame. Each group is five blocks of four integers:

- all eligible
- common (both restored)
- gained (only online restored)
- lost (only frozen restored)
- neither restored

Each block is count, candidate RGB8 SSE, frozen RGB8 SSE, online
RGB8 SSE. MSE is SSE divided by 3*count; zero count is undefined.
Do not compare only newly supported pixels or hide degradation on
the common domain. Temporal quality, real scenes and comparison
against competitive methods remain separate work.

## Tests and evidence

    sh build.sh
    python3 -Bu tests/material_online_chart_check.py /absolute/path/to/nex
    python3 -Bu tests/material_online_eval_check.py /absolute/path/to/nex
    python3 -Bu tests/material_online_mesh_check.py /absolute/path/to/nex

For an opt-in combined audit (after build):

    python3 -Bu tests/material_research_suite.py /absolute/path/to/nex --report /tmp/nex-online-audit.json

Add --parents to run the nine upstream material suites before the
three current suites. The runner stops at the first nonzero exit,
reports exact Git HEAD, tracked-tree cleanliness, executable and
stdout/stderr SHA-256 and wall time, and refuses overwriting an
existing report path. It does not register a new default CI job,
prove native VM conformance or measure RSS. Run focused commands
individually for RSS or route isolation.

Each focused test accepts --route run or --route interpret for isolation. The
six-frame fixture exercises novelty, relighting, conflict, invalid
HDR inverse, budget, capacity, nearest replacement, same-frame
conflict, occlusion, reappearance, cut, future mutations, preview,
learning disabled identity and invalid inputs. Independent Python
oracle covers final fit and all 48 PNGs per route (diagnostics
exact, accepted RGB within one code value, abstentions exact).
The evaluator fixture explicitly exercises all five scoring domains.
Actual 12x12 mesh benchmark starts with the first frame's admitted
sources, updates from a subset of the next frame, then scores both
frozen and adaptive methods. It removes original mesh/target PNGs
before inference and writes truth only for offline scoring. It
reports common/gained/lost/all domains without assuming improvement.

Independent JavaScript arithmetic transition check (not NEX run)
on the six-frame fixture: memory sizes [0,8,9,9,10,0], four fits,
two replacements (source 1 and 5), two novel admissions, two
historical conflicts, two capacity refusals, one budget refusal,
one weak inverse and one unmapped observation during active frames.
Final source order [2,3,4,9,10,6,7,8,28,34]. No runtime or image
quality claim for this branch yet. Clean builds, focused NEX
executions, native VM and full integration/physical M4 pending.
No main, default dispatch, old golden or tolerance changes.
