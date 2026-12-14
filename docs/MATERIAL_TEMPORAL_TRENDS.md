# Causal material trend reconstruction (experimental)

This branch extends the bounded online memory in #111. It is a
local affine temporal RGB predictor, not a neural video generator.
Inputs and geometry/lighting assumptions are unchanged. It uses
only the frozen pre-frame membership, never the current observations,
restored pixels or future colors. Copy the example
temporal-trend-policy.json alongside the online/causal policies.

For each eligible pixel already restored by the online method, choose
at most one retained, inverse-HDR-valid observation per earlier frame,
of the exact same object and face and strictly within the configured
3D radius. Nearest wins; ties retain first source order. Only the last
lookback frames are considered. Fit an affine trend to quantized
albedo RGB over the historical frame indices excluding the latest
observation. Predict that held latest observation. Reject unless
its per-channel error is bounded and its SSE strictly beats the
previous-observation persistence SSE by the specified margin.
Refit on all matched historical rows, bound slope, RGB range,
gap and distance from the last observation, and evaluate through
the current per-pixel HDR response. Gain blends in linear HDR;
negative response or saturated partial blend refuses. The upstream
blend must be 1000 unless trend gain is zero.

Policy fields: gain_q1000 (0..1000), radius_q1000 (1..2000),
lookback (3..7), min_frames (3..lookback), max_gap (1..lookback),
max_slope_q1000 (1..1000 per frame), max_validation_error_q1000
(0..1000), min_gain_sse_q1000000 (0..3000000, strict improvement),
allow_gap (0/1), max_forecast_delta_q1000 (1..1000).
allow_gap=1 can also consider upstream reason 4 (no grid support),
but never bypasses identity, locality, cut or other upstream refusal
codes. It does not synthesize new geometry or unseen identities.

    nex run /path/to/NEX/tools/creator_material_temporal_trend.nex 0

Mode -1 preflight, 0 all six PNG passes and report, 1..frames
only specified frame. Prefixes trend-frame_, trend-reason_,
trend-source_, trend-count_, trend-validation-base_,
trend-validation-fit_. Diagnostics are packed RGB24 integers;
SSE values use q1000 units squared rounded to nearest integer.
Status: 0 not considered, 1 zero gain, 2 insufficient frames,
3 stale, 4 bound refusal, 5 held prediction fails, 6 HDR refusal,
7 supported forecast, 8 forecast over grid gap. Source is the most
recent matched historical anchor (only nonzero on success).
Report includes the exact online memory report.

## Offline evaluation

Run both online and trend tools before making truth_NNN.png available.
Then run:

    nex run /path/to/NEX/tools/creator_material_temporal_eval.nex 0 1 5 200

Arguments mode, begin frame inclusive, end frame exclusive, radius
q1000 for nearest previous eligible local match and provenance check.
The evaluator checks candidate preservation for upstream refusals,
trend preservation on refusals, and source identity/observation/time
and locality on accepted forecasts. It cannot authenticate externally
generated files or prove membership; the focused oracle separately
checks membership. Image metrics cover all eligible frames; temporal
metrics only pairs inside the declared interval. Temporal matching
is nearest in descriptor local geometry, not estimated optical flow;
several pixels can match one previous pixel. RGB change SSE compares
predicted change with true change rather than penalizing real motion
or color change. Report blocks [count,candidate SSE,online SSE,trend
SSE] aggregate then each frame. Image groups all, supported forecast,
gap forecast, unchanged. Temporal groups all, either endpoint forecast,
unchanged. No target used by prediction.

## Verification

    sh build.sh
    python3 -Bu tests/material_temporal_trend_check.py /absolute/path/to/nex
    python3 -Bu tests/material_temporal_eval_check.py /absolute/path/to/nex

Both scripts accept --route run or interpret. Fixture has linear,
static and reversal surfaces, unmatched center and cut; source
membership, disabled exact identity, gap opt-in, stale refusal,
future mutation, preview and invalid policies are checked.
Separate JS arithmetic check on the two spatial endpoints of each
surface found held trend SSE 62/110 versus persistence 6281/5761
on linear material, 0/0 on static (reject), 39510/43081 versus
18417/18914 on reversal (reject). This is not actual NEX execution.
Full runtime, physical M4 and native conformance remain pending.
The nearest point approximation and RGB quantization can cause
incorrect trends; test on real textures before any default promotion.
No main, default, golden or existing tolerance changes.
