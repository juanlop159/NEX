# Fixed-gain motion confirmation

This experimental extension of #141 evaluates free-generated RGB8 clips.
The scorer does not train, tune gain, or use target latents as inputs.
Four trajectories use identical seeds and layout: neutral parent,
original parent, candidate with matched caption, candidate with swapped
caption. A separate positive semantic calibration selects the gain.
The motion confirmation uses that sealed choice, a new seed and fixed
curvature/mixed weights of 0.7/1.25.

The report contains the historical 13 metrics for each control, six
motion energies per control, weighted joint totals, minimum temporal
activity of both targets and their difference, and seven binary flags:

1. Every target pair has nonzero temporal activity in each clip and
   in their difference (at least three frames, width/height >=2).
2. No per-clip or pair historical or motion regression versus neutral.
3. The same guard versus original.
4. The same guard versus swapped captions.
5. Strict existing caption alignment guard per pair and aggregate.
6. Strict historical objective improvement versus neutral and original.
7. Strict weighted motion-energy improvement versus all three controls.

All seven must pass. No promotion occurs automatically. Target
activity can include flicker; it does not establish physical motion,
identity preservation or occlusion tracking. Mixed space-time errors are
not optical flow. The moving-object test has a stationary occluding
foreground element and opposite target motion, but it is a synthetic
counterfactual, not trained video or a quality benchmark.

## Commands

Use the previous two-phase calibration on this exact source revision,
with the motion checkpoint as candidate:

    python3 -Bu tests/paired_promotion_audit.py calibrate /absolute/nex /data /data/calibration.json --route run --seed 9182 --candidate /data/motion-factorized-flow.json

Record the printed manifest SHA-256 outside the output directory.
Then confirm with a distinct seed:

    python3 -Bu tests/motion_confirmation_audit.py /absolute/nex /data /data/calibration.json /data/motion-confirmation.json --route run --seed 311 --calibration-sha256 RECORDED_DIGEST

The host wrapper checks exact model and split hashes, calibration
report, executable, source, route, seed and sealed policy. It refuses
nonpositive gain, exact target reuse and existing output files. Only
confirmation data and two model snapshots enter the scorer's temporary
working directory. The wrapper records the additional motion-source
identity and does not retune on confirmation. Existing source hashes
bind exact input bytes, not authenticity, training provenance or
near-duplicate content. This is a supplemental confirmation gate, not
a replacement for the original independent semantic confirmation.

Direct native diagnostics (not sealed promotion evidence):

    nex run tools/creator_motion_confirm.nex 311 1 0 750 1000 500 700 1250 250

Requires factorized-flow.json, motion-factorized-flow.json and
token-confirmation.json. Outputs JSON on stdout; no checkpoint writes.

## Verification

    python3 -Bu tests/motion_confirmation_audit_check.py
    python3 -Bu tests/neural_motion_confirmation_check.py /absolute/nex

The host audit regression mocks native scoring and checks isolation,
digest/seed/model/target refusal and write-once behavior. The native
regression compares full scores against the independent Python oracle,
checks static rejection even with correct captions, opposite-motion
synthetic targets, reversed text and neutral controls. Runtime CI
must validate the exact SHA. No quality claim or tolerance changes.
