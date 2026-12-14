# Explicit material seam coherence (experimental)

This is a bounded deterministic optimizer for charts that are known
to share a continuous linear-RGB material across a boundary. It does
not infer geometry, UV topology, visibility, surface identity or
material continuity. Never use these constraints across real material
discontinuities merely because geometry is adjacent.

## Input and fit

Start with material-residual-pyramid.json from #106, including the
original chart coverage metadata. In the same directory provide
material-seams.json, for example:

    {"schema":"nex-material-seams/1","ids":[1,2],"xy_q1000":[1000,250,-1000,-250],"weight_q1000":[1000]}

Each pair has two distinct chart IDs, two boundary points each in
[-1000,1000]^2, and an integer weight 1..1000. Maximum 256 pairs.
Correspondence (including orientation) is caller supplied. Repeated
pairs add their weights; the schema does not authenticate topology.

    nex run /path/to/NEX/tools/creator_material_seam_fit.nex 0 8 500 4000 100 1 1000000
    nex run /path/to/NEX/tools/creator_material_seam_cross_fit.nex 0 8 500 4000 100 1 1000000

Arguments: mode (-1 preflight, 0 write), steps (0..32), rate q1000
(1..1000), strength q1000 (0..16000), minimum mass q1000, minimum
count, maximum observed variance q1000000. The first strategy fits
each level separately on pairs whose endpoints are both admitted at
that level. The second strategy fixes the finest admitted level
independently at each endpoint and fits those mixed-level constraints
jointly. It does not alter the selection rule.

The objective is sum_k mass_k ||c_k - c0_k||² +
strength * sum_j weight_j ||sum_k h_jk c_k||², with signed bilinear
stencil weights whose absolute sum is 2. The half-objective Hessian
is bounded above by diagonal d_k = mass_k + 2*strength*
sum_j weight_j |h_jk| (weighted Cauchy-Schwarz). Projected gradient
steps with rate <= 1 are non-increasing in exact arithmetic; finite
precision must be checked. Coefficients remain in [0,1].
Unrelated charts and unsupported nodes are not connected by the fit.
Zero steps, zero strength and no active pairs must leave colors
unchanged. Mass, count and original variance are frozen, not refitted.
Anchoring discourages but does not eliminate detail loss.

Outputs: material-seam-pyramid.json and material-seam-report.json;
cross strategy writes material-seam-cross-pyramid.json and
material-seam-cross-report.json. History triples are objective,
unscaled anchor SSE and weighted seam SSE, before and after every
update. Per-level strategy reports active counts by level; cross
strategy reports same/mixed counts and one joint history.
Original checkpoints are never overwritten. Paired output writes
are not atomic.

## Independent evaluation

Supply material-seams-heldout.json (same schema, disjoint pairs)
and material-heldout.json (the #105 held RGB schema).

    nex run /path/to/NEX/tools/creator_material_seam_eval.nex 0 100 1 1000000
    nex run /path/to/NEX/tools/creator_material_seam_cross_eval.nex 0 100 1 1000000
    nex run /path/to/NEX/tools/creator_material_seam_detail.nex 0 100 1 1000000
    nex run /path/to/NEX/tools/creator_material_seam_cross_detail.nex 0 100 1 1000000

Seam reports: total pairs, then two groups (same scale and mixed
scale), each [admitted pairs, baseline weighted SSE, fitted weighted
SSE, admitted weight sum]. Divide by three times weight sum for
weighted MSE. Unsupported pairs = total minus admitted in both
groups. Detail reports: aggregate then each chart, each with 14
values: seven for boundary, seven for interior. Each seven is
[observations, fine count, fine baseline SSE, fine fitted SSE,
fallback count, fallback baseline SSE, fallback fitted SSE].
Absolute RGB MSE uses three times supported count. Zero denominators
mean undefined. Identical coverage/level selection is required.
Do not accept smoother seams alone as evidence of improved texture.

    nex run /path/to/NEX/tools/creator_material_seam_render.nex 0 2 64 64 100 1 1000000 1

Separate seam-material.png, seam-coverage.png, seam-level.png
for the per-level strategy. Linear RGB8, not display-managed.

## Verification

    sh build.sh
    python3 -Bu tests/material_seam_check.py /absolute/path/to/nex
    python3 -Bu tests/material_seam_cross_check.py /absolute/path/to/nex

Optional --route run or --route interpret. Independent Python
dense oracles cover reversed chart orientation, a partially missing
fine edge, a third isolated chart, disjoint held pairs, detail
truth, zero-step identity, zero-strength/no-support controls,
coefficient and objective parity, exact cross-route files,
preflight and invalid-input non-overwrite. Raster masks and levels
are compared exactly; RGB within one code value (new test contract).

A separate JavaScript arithmetic prototype (not NEX execution)
on the synthetic fixture, with 8 updates, rate .5, strength 4:
4 held pairs (1 same-scale, 3 mixed). Weighted seam SSE baseline
0.234375 total; per-level fit 0.08154355558762117; cross-level fit
0.07847653011170109. Mixed group baseline 0.1953125, per-level
0.0641145614088492, cross-level 0.061047535932929116. Support
unchanged. Cross training objective 0.9375 -> 0.2415907019903094.
These are fixture arithmetic checks, not NEX results or general
perceptual quality claims. Real NEX build, focused tests, hosted
conformance and physical/native validation remain pending.

No main, default dispatch, original tolerance or golden changes.
