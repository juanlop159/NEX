# Joint RGB and occlusion-aware flow — experimental

This research block follows the owner's and Codex's recommendation to
prioritize learned RGB, complex motion, visibility and temporal coherence
over increasing attention complexity without evidence. It extends exact
PR #91. All production experiment code is NEX; independent Python
references are test-only. No downloaded data, pretrained model or remote
generation API is used. The existing hosted NEX runtime remains required.

The synthetic scene contains two opaque discs moving along opposing
curved trajectories. Their relative depth changes across the timeline.
An analytic visibility test selects the nearest surface, ties choosing
the lower identity. Local coordinates, signed object identity and depth
are explicit input conditioning, not learned object detection. The
analytic target uses distinct RGB surface colors and local shading.
The learned model predicts three channels jointly, not a scalar with
a post-render palette.

The model stores 185 parameters: two 4-to-2 spatiotemporal convolutions
(58 each), 2-to-3 output convolution (45), and four 2-to-2 token
projections (6 each). One input branch receives RGB state and
integration time, the other receives four geometry features. Hidden
features share a softsign activation; optional pooled frame attention
provides a residual. Modes 0 no context, 1 uniform context (zero
Q/K, shared learned V/output), 2 learned attention. Same initialization
and training stream across ablations; active trainable parameter counts
differ (161,173,185). Mode 0 currently still computes unused context
in forward; do not interpret these as matched wall-clock speed tests.

Flow matching uses seeded independent uniform RGB noise and a straight
interpolant to the analytic target. The base loss is mean squared
velocity error. The optional objective adds separately normalized
overlap-region, missing-history-region and matched temporal residual
terms. History is backward material-point projection with continuous
visibility and nearest prior pixel identity checks. No temporal loss
is applied across unavailable correspondence. The temporal term matches
differences of velocity errors, not absolute colors; evaluation measures
differences of generated RGB errors relative to the analytic target.
Missing history includes disocclusion, out-of-frame and conservative
sampling rejection, not just true disocclusion.

Use a fresh directory and copy examples/creator/ro-job.json to
ro-job.json. Train via creator_ro_train.nex -1 (preflight) or 0
(writes ro-weights.json). Render via creator_ro_render.nex -1
(preflight), 0 (all frames), or N (frame N-1). Training seed, updates,
attention and temporal weight must match the checkpoint. Checkpoints
are trusted local files; this is not authentication or atomic writing.
Frames 1..8, dimensions 2..16, volume*steps<=2048, integration steps
2..16; fps divides 48000. Training uses 3x4x4; rendering at other
admitted sizes is not proof of resolution generalization.

Outputs are learned frame_NNN.png, analytic target_NNN.png, replicated
stable id_NNN.png, repair_NNN.png (white if history unavailable,
including first frame), overlap_NNN.png (white if both discs cover
the sample). IDs are 0/1/2, not display intensity. The repair mask is
a diagnostic, not an actual learned inpainting output.

See RGB_OCCLUSION_EVIDENCE.md for ablations, limitations and validation.
