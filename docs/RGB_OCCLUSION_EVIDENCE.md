# Joint RGB and occlusion learning evidence

Parent PR #91 d39a889f3761a17faa652bf34c8ce36d11ca5de0.
Frozen Linux AMD64 NEX 0.0.18 executable SHA256:
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.
Isolated reconstructed source tree, not a clean build. 19 of 20
new NEX/Python source blob hashes matched explicitly. ro_network.nex
returned a different blob hash during verification despite matching
visible source; exact clean-head execution remains required.

## Actual isolated tests

ro_check.py: 8156 independent scene/gradient comparisons across run
and interpret, exact route text, maximum absolute error
6.0434032778111657e-11. The 5x8x8 fixture has 38 overlap samples,
182 valid prior samples, 74 missing-history samples after frame zero.
Gradients cover every stored parameter in all three attention modes
with nonzero overlap, missing-history and temporal weights.

ro_render_check.py: 1440 exact channel comparisons across routes,
15 byte-identical PNGs, four-update checkpoint parity, exact preview
and 10 invalid jobs refused without images.

## Ablations

Execute creator_ro_bench.nex MODE 128 TEMPORAL_Q1000 under run.
Modes 0/1/2 use the same seed 17 and training conditions, each tested
with temporal weights 0 and 1000, other optional weights zero.
Three held conditions use shift .35-.37*i and speed -.45+.41*i,
noise seed 71+27*i. Training and evaluation volumes 3x4x4. Four
midpoint steps. Weighted pooled evaluation MSE (global, overlap,
missing history, motion-compensated residual), respectively:

    0 / 0       .023304344644 .019365354841 .024531343718 .034196195490
    0 / 1000    .023246200567 .019092939494 .025089151051 .024747555557
    1 / 0       .023289045474 .019662183296 .024352621221 .034339574037
    1 / 1000    .023246822728 .019053482160 .025009508528 .025035329582
    2 / 0       .023289045948 .019662209780 .024352609101 .034339569194
    2 / 1000    .023246821502 .019053516729 .025009485367 .025035325236

Pooled channel counts: 432 global, 36 overlap, 153 missing history,
135 matched temporal. Temporal supervision improves matched residual
while missing-history MSE worsens slightly. Uniform and learned
attention are essentially tied. No statistical superiority claim:
one training initialization and three held conditions, tiny synthetic
scenes with known geometry. Extended interpreter training and resource
benchmark remain pending. No claim of real-world perceptual quality.

The five-frame 8x8 example generated learned RGB and diagnostic passes
using NEX. It was muxed at 24 fps by NEX movie with 10000 samples per
channel of 48kHz stereo PCM silence; ffprobe independently confirmed
5 MJPEG frames and PCM stream. AVI SHA256:
e6d373a1c0e52650180fc7a5b24fd14295fbf49da34cd0f3145983280900e575.
Checkpoint SHA256:
afe4b4c16d29857f33965bd6e839602678ef952b780c59c80f69b89d5a93f988.

## Codex handoff

Build exact PR head in a separate macOS arm64 worktree. Run
python3 tests/ro_check.py /absolute/path/to/nex and
python3 tests/ro_render_check.py /absolute/path/to/nex, then all six
benchmark variants above. Compare counts, metrics, route output,
runtime and RSS. Recheck ro_network.nex exact source and report any
difference before merging. Keep parent stack, full Linux/macOS CI,
native and hosted conformance gates. No changes to default inference
dispatch or Codex Vision branch.

Next experiment: richer scene families with separate object identity,
appearance and geometry, disocclusion-specific targets, material-point
transport, and multi-seed holdouts. Compare direct transport and
visibility-aware learning before adding larger attention. Evaluate
whether improved temporal scores trade off sharp detail or newly
visible surfaces. The model is a research prototype, not a frontier
image/video generator.
