# Causal material capture — experimental

This opt-in bridge converts explicitly admitted RGB8 observations from
an existing mesh-transfer job into a reusable coordinate-based material
field. It does not infer geometry, visibility, identity or lighting.
It requires the established mesh-transfer descriptor, including object
and face IDs, local material coordinates and quadratic HDR response.
The existing candidate/observed/eligible images are loaded and validated;
the admitted observation mask must be disjoint from eligibility.

Copy examples/creator/material-capture-policy.json to
material-capture-policy.json. The fields are object_id (1..254), face
(1..128), before_frame (1..frame count, exclusive zero-based frame
boundary), horizon (1..8 frames), basis (0..2), ridge_q1000000
(1..1000000). Only explicitly observed samples of that exact object
and face inside [max(0,before_frame-horizon),before_frame) enter
the inverse HDR bank. Invalid inversions, saturation and weak or
nonmonotonic responses are rejected as in #98. Chart and recovered
albedo are quantized to q1000; sample weights are rounded q1000
reciprocal age relative to before_frame. Future candidate values and
observation labels cannot affect the result for otherwise valid inputs.

    nex run /path/to/NEX/tools/creator_material_capture.nex -1
    nex run /path/to/NEX/tools/creator_material_capture.nex 0

Preflight performs selection and the actual fit before writing. Mode 0
writes material-samples.json, material-field.json and
material-capture.json (one-based original linear sample indices,
identity, frame boundary and horizon). Insufficient sample count or
fit/checkpoint refusal occurs before writing. Existing outputs can
be overwritten on success; multiple file writes are not atomic.
The captured model can be retrained byte-for-byte from the exported
samples using creator_material_field_train.nex, evaluated using
creator_material_field_render.nex, or baked into the opt-in existing
mesh tile pipeline. The capture represents one material face and is
not an automatic full-object atlas, calibrated coverage or confidence
estimate. Coordinates outside the observed region may extrapolate
incorrectly. No target images, externally trained parameters or
reconstructed history admitted automatically.

## Actual validation

Parent #102 f723178404e60bf71b2991f17bfca17e62ff4ffc.
Frozen Linux AMD64 NEX 0.0.18 executable SHA256
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.
Local reconstructed source tree, not a clean build. All four new
code/test/example blobs checked against Git. Actual process test
tests/material_capture_check.py passed both routes: 23 admitted
samples (one saturated sample refused), exact source indices,
q1000 chart/albedo/age weights, 24 independent coefficient comparisons
(max error 6.6613381477509392e-16), 288 RGB channel comparisons,
three byte-identical JSON outputs and atlas, standalone retraining
parity, future RGB/mask mutation invariance and eight malformed or
insufficient policies refused without overwriting files.

Separate actual renderer demonstration, run only: use
examples/creator/mesh-transfer.json with width/height 12, frames 4,
and remove the texture suffix of the first material (constant RGB
.65,.24,.10). Extract descriptors/beauty with creator_mesh_transfer.nex.
Copy mesh_NNN.png to candidate_NNN.png; admit only non-background
pixels of the first three frames, all eligibility masks zero.
Capture object 1 face 1, before_frame 3, horizon 3, basis 0, ridge
1000, and render 64x64 z=0 from the checkpoint. 13 samples, 12
coefficients, 281-byte checkpoint. Actual albedo atlas MSE against
constant known material 1.0897301118159618e-5. This uses original
renderer RGB as trusted observations, not a target at inference;
the known material is used only to score. It is not evidence for
high-frequency or unknown real-world material recovery.
Checkpoint SHA256 f2db03598f3b8f808b4b0de9887edb79662a6bf72f4fbecbd35879e5d3a060ce.
Decoded RGB24 SHA256 74706c0495bfaa1251fc72aec968b60574e52fdfac382c7ef529c1cb35528898.

Independent #102 clean Linux report (#55 comment 7684681772)
completed all four suites and 144 benchmarks. Frozen atlas RGB24
independently decoded to SHA256
68f58650b0ebbcb63fea63f6132c504938869654977dae381f5c16062ad5e14e,
equal to clean Linux; this closes that single atlas encoding
difference, not all previous raster questions.

Validate new exact head with python3 -B tests/material_capture_check.py
/absolute/path/to/nex on clean Linux and physical M4. Record exact
source/executable hashes, exits, wall time/RSS. No main or default
changes; Apple Silicon and full stack gates remain pending.
