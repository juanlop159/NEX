# View-dependent appearance evidence

Parent #94 2152b77f45cd55eb009b873eaedb02c8f5bad67e.
Frozen Linux AMD64 NEX 0.0.18 executable SHA256:
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.
Isolated reconstructed local tree, not clean compiler build.
13 new NEX/Python source blobs verified against local content:
12 initially matched; ra_io.nex remote missing pixel-loop increment
was detected, corrected, and its updated blob matched the locally
tested version b7decfe29919646c80c0a45049cbfed588843979.
The local suite was rerun after the documentation comment change.

Actual two process-level tests:
- ra_check.py: 8640 independent RGB/diagnostic channel comparisons,
  160 identical PNG pairs, 14 invalid-input refusals, exact preview,
  exact noneligible output, future mutation does not affect past.
  Saturated and low-gain historical observations excluded.
- ra_scene_check.py: 76800 independent geometry/appearance values,
  maximum discrepancy 2.6145752229922437e-14; 12 exact route pairs.
  Counts include repeated geometry across all four methods and both
  execution routes, not independent scenes or unique parameters.

Three 5x8x8 variants, clean frames 0 and 2 as observations, noisy
selected object candidates in frames 1/3/4, radius .8, horizon 4,
full base blend. Linear RGB selected-region MSE:

    variant   candidate      raw-copy       relit          confidence
    -1        .018075994766  .010811846194  .002986628373  .008467563178
     0        .018221316157  .009711413174  .002753811535  .008423839364
     1        .018334765537  .011224678583  .002669208173  .008522474135
    mean      .018210692153  .010582645984  .002803216027  .008471292226

Mean is unweighted across three variants. Relit reconstruction reduces
mean error about 84.6% relative to candidate. Confidence blending
is more conservative and worse than full relighting under known
lighting and clean observations. No evidence here that the confidence
heuristic helps under unknown lights or corrupted historical inputs.
No real-world perceptual or model-superiority claim.

Actual NEX 5x14x14 demonstration (variant 0) with quantized
descriptors and RGB8: 158 selected, 150 recovered, 60 older anchors;
all 822 noneligible pixels unchanged. Independent PNG linear RGB
MSE .017396959837974808 -> .0017896561094438766;
display-domain MSE .03162321534885155 -> .0024482307194409157.
The observations are analytic, not prior model-generated images.
The NEX movie command exported five MJPEG frames at 24fps, with
48kHz stereo PCM silence; independent ffprobe verified the streams.
AVI SHA256:
a32c6ae17fe99e06c07b6d777bd306720b7fe84a267f1c9fd4a6de23110bda43.
Prepared job SHA256:
5fda04c7a1620922ac07744c3a05afa68e2ef812d9b73e795f390b36c16da0d7.

## Codex handoff

Validate exact PR head in a separate macOS arm64 worktree:
python3 tests/ra_check.py /absolute/path/to/nex
python3 tests/ra_scene_check.py /absolute/path/to/nex
Reproduce creator_ra_demo.nex 14 0 and creator_appearance_memory.nex 0.
Record source/executable SHA, elapsed time, RSS and failures. Full
clean Linux/macOS and native conformance plus parent-stack gates
remain pending; #93 parent source discrepancy remains unresolved.
No main/default dispatch/Vision changes.

Next experiment: deliberately misspecified illumination and noisy
historical observations, held-sequence confidence calibration against
raw and relit baselines, and a bridge from the existing 3D renderer's
material/lighting passes. Do not train on evaluation target pixels
or treat analytic light descriptors as learned. Only introduce a
learned confidence estimator if it beats fixed and heuristic blends
on separate scenes. The larger goal remains an open NEX-native
creative engine; this block is a mathematical reconstruction component.
