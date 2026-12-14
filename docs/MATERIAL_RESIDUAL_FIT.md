# Material residual fit — experimental

Fit RGB grid coefficients jointly across the samples within each chart
and resolution, starting from the weighted node moments of #104.
This is a deterministic projected weighted least-squares solver,
not a neural generator. Each chart is independent.

For bilinear weights h_ik, observation weights w_i and target RGB y_i,
minimize sum_i w_i ||sum_k h_ik c_k - y_i||². Each iteration uses
g_k = sum_i w_i h_ik (prediction_i - y_i) and updates c_k by
clamp(c_k - rate*g_k/mass_k, 0, 1). Zero-mass nodes are unchanged.
Because the nonnegative stencil weights sum to one, Jensen's inequality
bounds the weighted quadratic Hessian (for half SSE) by the diagonal
mass matrix. For rates in (0,1], exact arithmetic projected steps do not
increase training SSE. Finite precision and generalization must be tested.

    nex run /path/to/NEX/tools/creator_material_pyramid_train.nex 0 3 3
    nex run /path/to/NEX/tools/creator_material_residual_train.nex 0 3 3 4 500
    nex run /path/to/NEX/tools/creator_material_residual_compare.nex 0 100 1 1000000

Render independently without overwriting baseline PNGs:

    nex run /path/to/NEX/tools/creator_material_residual_render.nex 0 2 64 64 100 1 1000000 1

Outputs residual-material.png, residual-coverage.png and residual-level.png.
The 8x8 regression compares masks and level bytes exactly, RGB to within
one code value against the independent oracle, and exact PNG bytes across
NEX routes. This is a new test contract, not a relaxed existing test.

Train args: write mode (0) or preflight (-1), coarse side, number of
levels, steps (0..32), rate q1000 (1..1000). Inputs patch-samples.json.
Outputs material-residual-pyramid.json and material-residual-report.json.
The latter contains weighted training SSE per level before and after
each update. Zero steps must reproduce the original pyramid. Original
mass, count, observation variance and chart boundaries are retained:
variance remains a support statistic, not the fitted prediction error.
No writes to material-pyramid.json. Two output writes are not atomic.

Compare reads both pyramids and the disjoint material-heldout.json
from #105. Args are mode and the same support gates as #105.
It requires exact equality of support metadata and selected scale.
Report groups (aggregate, then per chart) contain: observation count,
fine-supported count, fine baseline SSE, fine fitted SSE,
fallback-only count, fallback baseline SSE, fallback fitted SSE.
Divide SSE by three times the matching supported count for MSE.
Zero denominators are undefined. Caller must ensure identical source
samples and genuine held-out provenance. This comparison cannot prove
physical visibility, natural texture quality or temporal consistency.

    sh build.sh
    python3 -Bu tests/material_residual_fit_check.py /absolute/path/to/nex

The independent dense Python oracle tests coefficients, monotonic loss,
zero-step identity, paired held metrics, support mismatch rejection,
preflight, invalid training and unchanged checkpoints. Optional --route
run or --route interpret. Runtime code is NEX; Python is test-only.

A separate JavaScript arithmetic prototype (not NEX execution) on
156 training observations / 32 held positions with 4 steps and rate .5
gave training SSE 3.55289 -> 2.70360 (3x3), 1.14895 -> .86320 (5x5),
0 -> 0 (9x9). At permissive support, fine coverage stayed 8 and fallback
20; fallback SSE approximately .12003 -> .07100. JS rounding differs
from Python round at ties; use the Python oracle for exact comparison.
No claim of runtime parity or generalized improvement yet.

Clean NEX build, both routes, M4 physical and native/full-stack checks
pending. No defaults, goldens or existing thresholds changed.
