# Held-out material evaluation (experimental)

This optional NEX evaluator is a follow-on to #104. It compares strict
finest-scale prediction with finest-admitted fallback against supplied
held linear RGB observations. It neither fits a model nor modifies the
material pyramid. Keep the training observations separate; the caller
must establish disjointness and provenance. This is not a visibility or
neural texture quality benchmark.

In the checkpoint directory, supply material-heldout.json:
`{"schema":"nex-material-heldout/1","ids":[1],"xy_q1000":[125,-375],"rgb_q1000":[250,500,750]}`.
At most 1024 observations, chart IDs from the checkpoint, coordinates
from -1000 to 1000, colors from 0 to 1000. No training data is read.

    nex run /path/to/NEX/tools/creator_material_heldout_eval.nex -1 100 1 1000000
    nex run /path/to/NEX/tools/creator_material_heldout_eval.nex 0 100 1 1000000

Arguments: preflight (-1) or report (0), minimum mass q1000, minimum
node count, maximum variance q1000000. The report contains 7 metrics
per group (aggregate first, then each chart in order):

1. Number of held observations.
2. Number supported by the finest grid.
3. Number supported by any admitted scale.
4. RGB sum of squared error on finest support.
5. RGB sum of squared error on adaptive support.
6. RGB sum of squared error on fallback-only support.
7. Adaptive RGB sum of squared error on common support.

For any group, finest coverage is metric 2 / metric 1. Adaptive coverage
is metric 3 / metric 1. Common-domain MSE is metric 4 or 7 divided by
three times metric 2. Fallback-only MSE is metric 6 divided by three
times (metric 3 minus metric 2). A zero denominator means undefined,
not perfect. Report raw metrics to avoid inventing values. Adaptive
predictions equal finest predictions where the latter are supported.
Report unknown regions separately; never compare differently supported
global MSEs as if they were a controlled comparison.

Validation in a clean checkout:

    sh build.sh
    python3 -Bu tests/material_heldout_eval_check.py /absolute/path/to/nex

The independent test uses two analytic textures, a sharp edge, sparse
and dense regions, 32 disjoint held positions, three support settings,
per-chart and aggregate oracle SSE, preflight, invalid inputs, immutable
checkpoint checks and exact cross-route report bytes. Use --route run
or --route interpret to diagnose individually. No external model weights
or runtime Python dependency. Python is an independent test oracle only.

This change is a candidate: NEX execution, full conformance, native VM
and physical M4 remain pending. No default or CI threshold changes.
