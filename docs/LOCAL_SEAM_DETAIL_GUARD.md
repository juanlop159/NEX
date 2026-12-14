# Local seam detail guard (experimental)

The #108 audit found that globally fitting a smooth union can damage
texture detail just inside the boundary. This opt-in correction keeps
the original residual pyramid unchanged, reads the joint seam-fitted
pyramid, and blends only in a compact region around explicitly
corresponding and mutually supported endpoints. The two checkpoints
must have identical mass, count, observed variance and topology.
No new support is invented.

Inputs: material-residual-pyramid.json, material-seam-cross-pyramid.json,
material-seams.json (the #108 fitting pairs), and local-seam-policy.json
(see examples/creator). The policy sets the original support gates,
fallback selection, normal width, tangential radius, and maximum gain,
all explicitly quantized as in the example.

For distance d and positive radius r, T(d,r)=0 for d>=r; otherwise
T=(1-d/r)^2*(3-2*(1-d/r)). For each mapped endpoint, multiply the
normal and tangential tapers, and take the maximum contribution over
endpoints for the same chart. Corner endpoints contribute on both
incident chart boundaries; do not supply them unless this is intended.
The blend is gain times that maximum. If the weight is zero, the
baseline values and metadata are returned exactly. If support is
absent, return unsupported; no fitting or confidence extrapolation.
Only RGB changes, not selected grid level, support or variance.

    nex run /path/to/NEX/tools/creator_material_seam_local_render.nex 0 1 32 8
    nex run /path/to/NEX/tools/creator_material_seam_local_eval.nex 0 250

Render writes separate color, coverage, level and blend-weight PNGs
(local-seam-{material,coverage,level,weight}.png). The second command
uses material-seams-heldout.json and material-heldout.json from #108.
Its second argument is the near-interior distance q1000, independent
of the correction width. Mode -1 preflights; 0 writes. No checkpoints
are written by either tool.

local-seam-eval.json reports seam metrics: total pair count, then
same-scale and mixed-scale blocks of five [supported pair count,
baseline weighted SSE, global weighted SSE, local weighted SSE,
sum of weights]. Detail metrics: aggregate then every chart, each
18 values, three groups (exact edge, near interior, far interior).
Each group is [observations, supported count, baseline SSE, global
SSE, local SSE, number of changed supported RGB predictions].
Near interior is 0 < min(distance to any chart edge) <= threshold;
an arbitrary edge need not be a mapped seam. All SSEs use linear RGB.
MSE is SSE divided by three times supported count or weight sum;
empty groups have undefined MSE.

## Optional offline calibration

Use separate material-seams-calibration.json and
material-calibration.json, plus local-seam-guard.json.
These are calibration observations, not final confirmation targets.
Never use final test observations to choose the gain. The caller is
responsible for disjoint provenance and scene/texture representativeness.

    nex run /path/to/NEX/tools/creator_material_seam_local_calibrate.nex 0

Five discrete gain trials (0,25,50,75,100% of max, rounded down
to q1000). A trial must have the configured minimum supported pairs,
and each mapped chart must have minimum supported samples in all
three groups. Edge absolute color SSE must not increase on any
mapped chart. Near/far SSE may increase by at most 3*count times
the explicit per-channel MSE budget. Choose strictly lower seam
SSE than the zero-gain baseline, or return zero. Equal scores do
not select a larger gain. Missing support forces zero gain.
The report gives selected index, gain_q1000 and trial rows
[index,gain,guard_pass,local seam SSE,baseline seam SSE].
It never edits the policy automatically: copy the selected gain
to a separate policy and evaluate on untouched confirmation data.

## Validation

    python3 -Bu tests/material_seam_local_check.py /absolute/path/to/nex

Independent oracle, disjoint fitting/calibration/confirmation pairs,
48 RGB observations per calibration/confirmation set, exact protected
interior, isolated chart, zero gain when calibration coverage is missing
or wider correction damages detail, and refusal of support mismatch.
Raster mask and level exact; color and weight within one byte of oracle;
exact cross-route files. No default or existing tolerance changes.

Separate arithmetic JS prototype (not NEX execution), 4 held seam pairs:
baseline SSE 0.234375, global 0.07847653, localized 0.08333132;
near interior SSE baseline/local ~0.000002516, global ~0.01247659.
Thus local correction sacrifices a little seam improvement to avoid
the known detail regression on this particular sweep. JS rounding
differs from Python at ties. No general quality or runtime claim.
The compact taper is continuous but max across endpoints can have
derivative kinks; a seam narrower than one raster sample can disappear
at low resolution. Incorrect correspondence, calibration overfit,
spatially varying material and real perceptual tests remain open.
Full NEX execution, native VM and integration checks pending.
