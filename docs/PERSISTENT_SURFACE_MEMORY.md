# Persistent surface memory — experimental

This is a bounded, causal post-generation reconstruction component for
NEX-authored scenes. It does not train a new neural network. It extends
the joint RGB flow of PR #93 with explicit historical surface identity,
local coordinates, observation admission and a small fitted RGB appearance
function. It uses no external pretrained weights, ML package or generation
API. The hosted NEX runtime is still required.

## Memory contract

Each sequence sample has a stable identity 0..254 and a surface-local
coordinate pair in [-1,1]. Identity 0 may represent background. The
caller must ensure the identities and coordinate charts represent the
same physical material throughout the job. The component cannot infer
identity, geometry or visibility from arbitrary input video. In
particular, identity reuse, inconsistent UV charts, changing illumination,
specular surfaces and nonrigid appearance can invalidate historical color.

A sample marked observed is an explicitly admitted raw observation.
A sample marked eligible may be reconstructed. The masks must be
disjoint. Only observations from strictly earlier frames can contribute.
The reconstructed output is never recursively reinserted into memory.
No future observation or current-frame observed sample is consulted.
The bounded horizon is 1..7 frames; the radius is 0..2 in local coordinate
units. Nearest observations require equal identity and a squared
coordinate distance within radius squared. Equal distances choose the
latest linear sample index.

Methods:
- 0: preserve candidate RGB.
- 1: nearest observation in the immediately preceding frame only.
- 2: nearest observation across the admitted history horizon.
- 3: if a nearby observation exists, attempt an affine RGB fit from
  all admitted earlier observations of that identity within the horizon,
  otherwise preserve candidate. At least six observations, two-dimensional
  covariance determinant > 1e-6 and query inside the coordinate
  bounding box are required for the fit. Slope ridge = 1e-6.
  If the fit fails, fall back to nearest. This is a bounding box guard,
  not a convex-hull, view-dependent confidence or occlusion certificate.

The blend is q1000 in [0,1000], with 0 preserving all candidate bytes.
The fit estimates an affine color function of local surface coordinates.
It is least squares, not a learned neural world model. The color
representation is normalized display RGB8, not calibrated linear HDR.

## General workflow

Use a fresh directory. Write surface-memory.json with frames (1..8),
height/width (2..16), total volume <=1024, flat ids (one per pixel)
and uv_q1000 (two per pixel), method, radius_q1000, horizon, blend_q1000.
Supply aligned candidate_NNN.png, observed_NNN.png and eligible_NNN.png
for every frame. The masks are RGB8 replicated binary 0/255. The
candidate is both the fallback image and source of explicitly marked
observations. Do not label a generated pixel as trustworthy by default.

    nex run /path/to/NEX/tools/creator_surface_memory.nex -1
    nex run /path/to/NEX/tools/creator_surface_memory.nex 0

Mode -1 evaluates without writing; mode 0 writes all frames; positive N
writes frame N-1. Outputs: frame_NNN.png (reconstruction), source_NNN.png
(RGB24, one-based nearest historical sample index, 0 unavailable),
method_NNN.png (replicated values 0 preserved, 1 nearest, 2 fitted)
and age_NNN.png (replicated frame distance to the nearest anchor).
For a fitted pixel, source/age identify the nearest qualifying anchor,
not every observation used in the fit. The JSON report counts selected,
recovered, older-than-one-frame anchors, and fitted samples.

## Adapter for original RGB flow

Render the existing ro-job.json using creator_ro_render.nex. Copy the
original frames and job into a fresh memory directory. Copy
examples/creator/memory-policy.json there. The adapter derives identity,
local coordinates and missing-history eligibility from the analytic
disc geometry of the RGB experiment; it does not read target PNGs.
Only the explicit observed_frames list admits candidate frames as
observations. The first frame and admitted observation frames are never
eligible. Missing history includes visibility and sampling rejections,
not only true disocclusion.

    nex run /path/to/NEX/tools/creator_ro_memory_prepare.nex -1
    nex run /path/to/NEX/tools/creator_ro_memory_prepare.nex 0
    nex run /path/to/NEX/tools/creator_surface_memory.nex 0

Preparation copies original RGB to candidate_NNN.png, writes the
general job and masks, and leaves the original frame files unchanged.
Restoration writes frame_NNN.png, replacing those output names.
Candidate originals remain separate. Preflight validates inputs before
output; this does not make multiple output writes atomic.

This adapter is specific to the known analytic disc scene. General
3D scenes still require material-point charts and trustworthy visibility
information from the rendering/geometry pipeline. A later learned
integration should compare raw transport, surface fitting, adaptive
confidence and conditional generation under changing appearance,
with independent held-out scenes and no target leakage.
