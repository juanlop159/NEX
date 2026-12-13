# Conditioned attention flow — isolated evidence and validation handoff

Parent: PR #89 at 73a21d3defbe533c162f7ae7075469d0cdb1ac32.
Frozen Linux AMD64 NEX 0.0.18, NEXBC1; executable SHA256:
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.
Local runtime tree was reconstructed from repository text and a frozen
release. All 24 new/changed NEX source files and eight new Python
test/oracle files matched Git blob hashes; both parent Python helper
blobs matched as well. This is not a clean compiler build or complete
repository conformance.

Actual five process-level scripts completed individually on the local
runtime (each tested run and interpret where specified):

- ca_operator_check.py: 410 parameter/input gradient values across
  routes, exact route text; max independent central-difference
  discrepancy 1.6850405966384319e-10. Four-update training parity exact.
  64-update run held-condition MSE 0.057681180503712869 ->
  0.015669941684885891 (independent generation oracle confirmed).
  This is synthetic scalar sequence error, not perceived quality.
  The 64-update training path was not compared to interpret.
- ca_render_check.py: 1152 RGB channel values across routes, exact
  independent oracle; 3 PNG files byte-identical, exact preview, 10
  invalid jobs refused without PNGs.
- ca_edit_check.py: three mask cases, two routes, 3456 exact RGB
  channel values, 9 route-identical PNGs. Mixed mask preserves 128
  of 192 pixels exactly; two invalid binary masks refused. The
  independent oracle confirms the constrained scalar integration
  and exterior merge, not perceptual plausibility.
- ca_adam_check.py: 588 values across routes, exact independent
  scalar Adam fixture and exact route text.
- ca_resume_check.py: 8+8 updates equals uninterrupted 16 exactly
  in both routes; state and exported inference weights byte-identical,
  12 invalid operations refused without checkpoint overwrite.

Total 998 numerical gradient/optimizer values, 4608 RGB values and
24 invalid-input refusals across the listed suites. Counts refer to
fixture comparisons, not unique parameters or quality scores.

Reproducible SGD (seed 17, 64 updates, ca-scene.json example) SHA256:
ca-weights.json:
7e5a45ab121de711709c079742341d574cebec6efe85a39bb895ea0b3af04f58
frame_000.png:
d4bf109e58d7c66c72406f139378964f8773102cd6c2eec0de638bf09d434587
frame_001.png:
768eb89c326f36c2ad708a85aaad5125ef6db8164e66c19a2d13cc7b4ea50e64
frame_002.png:
3f33c2c7a9421be034be5bd645f4dcb1b987f6a3b0efc50fb7bf1369d67d7522

Adam seed 17, rate .02, clip .7, 16 total updates SHA256:
ca-state.json:
bd421d1393067ca3d834ff66d6b31697846edff22302715a22eb81f5b263c449
ca-weights.json:
f8a48ed239f697ec40c24d96405046a0801d3b86c517fc350a72dad2143ac225

## Codex handoff

Validate the exact PR head in a separate worktree. Record source SHA,
executable SHA, OS/architecture, elapsed time and RSS. Use a fresh
macOS ARM64 NEX build and execute the five tests above individually,
passing the executable path. They are registered in image_hosted_check.py.
Also compare creator_ca_probe.nex 1 64 across run and interpret,
and benchmark 128/256 updates only if practical. Record timeouts as
failures/limits rather than loosening tolerances. Full clean Linux and
macOS conformance, native backend and all parent stack gates remain
pending. No modifications to default neural inference, main, active
Codex Vision work, old goldens or tolerance settings.

Next model experiment: learn joint RGB and richer spatial token context,
with a held-condition baseline and explicit attention ablation before
claiming improved generalization. Expand only with measured compute and
quality evidence; do not infer frontier capability from tiny synthetic
fixtures or commit counts.
