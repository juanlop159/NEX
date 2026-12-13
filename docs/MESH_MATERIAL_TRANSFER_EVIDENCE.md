# Mesh material transfer — isolated evidence

Parent #96: 058df15a0504269637730729597168831cdaa772.
Frozen Linux AMD64 NEX 0.0.18 NEXBC1 executable SHA256:
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.
Artifact archive checksum verified. Git clone failed DNS; source
reconstructed in the frozen runtime tree, not a clean build.
Eight new NEX source blobs and both new test scripts were checked
against local hashes. Critical parent shader, BRDF, geometry,
frame, job and creator mesh blobs also matched.

## Actual isolated core test

tests/mesh_transfer_check.py completed with both run and interpret:
3888 numerical comparisons over 18 curve/exposure fixtures, max
absolute inverse discrepancy 1.862645371275562e-9 against a direct
quadratic-root oracle, 297 ambiguous/saturated channel refusals per
route. 4752 exact independent output values over nine material
memory fixtures, exact route stdout. At full blend the valid fixture
recovered all 12 selected samples (RGB8 sum squared error 100364->6);
weak response case recovered 8, saturated case 6. The fixture uses
deliberately simple material curves and does not measure artistic quality.

## Actual mesh bridge

Three 8x8 frames of two moving/rotating triangle meshes, one checker
texture, one partly metallic surface, two colored lights and camera
translation. Maximum shader calibration relative residual
2.220446049250313e-16. The full integration test
tests/mesh_transfer_bridge_check.py --route run passed 1728 exact
independent output channels, original renderer beauty byte parity,
identity parity, albedo/texture-independent descriptor bytes,
exact preview and three invalid-input refusals.
Changing base and alternate texture colors changes reference beauty
but leaves the descriptor identical. The restore process did not
receive target/reference PNGs.

Focal actual run and interpret calibration and restoration invocations
produced byte-identical descriptor and 18 PNG pairs (nine extraction,
nine restoration); interpreter extraction elapsed 4.89 s / 30536 KB
peak RSS for this isolated invocation. The full combined integration
suite and the full interpreter-only suite exceeded the local 40s
command deadline. Do not claim full interpreter suite approval.

The selected region contains eight pixels (24 RGB channels).
All eight had historical support. Independent comparison to the
original renderer target, actual NEX outputs:

    radius   blend       selected RGB8 SSE
    .45      0           28135
    .45      .50         21334
    .45      1           29665

Partial blend improves SSE 24.17% relative to the deliberately
corrupted candidate. Full blending worsens it 5.44%. The partial
blend was examined after the negative result, not chosen on held-out
data; no general advantage or optimal blend claim. Texture averaging
remains a material reconstruction limitation even with essentially
exact lighting transfer. This is a small procedural mesh example,
not a neural text-to-video quality benchmark.

## Codex handoff

Build exact PR head in an isolated macOS arm64 worktree. Run:
    python3 tests/mesh_transfer_check.py /absolute/path/to/nex
    python3 tests/mesh_transfer_bridge_check.py /absolute/path/to/nex
The latter accepts --route run or --route interpret for focused
diagnosis. Record source and executable SHA, timings/RSS, failures,
and compare exact descriptor and PNG outputs. Full clean Linux/macOS
CI, native parity and parent stack gates remain pending, including
the unresolved #93 source discrepancy. Do not change default dispatch
or merge before those gates.

Next: texture-edge-aware local features, multi-resolution surface
memory and multi-scene/seed held comparisons of candidate-only,
nearest, weighted and confidence-gated reconstruction. Train
confidence only on separate scenes and require a significant,
repeatable gain against fitted constant blend. Bridge to learned
RGB refinement without reference target leakage. No frontier
quality claim.
