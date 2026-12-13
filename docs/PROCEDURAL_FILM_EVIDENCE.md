# Isolated procedural materials and film evidence

Parent: PR #83, af72f7a0d2374b8afcb49d22c31ee677fe404a5e.
Frozen Linux AMD64 NEX 0.0.18 (NEXBC1), artifact 16617547341.
Executable SHA256:
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.

The archive checksum and executable SHA were verified. Full Git clone
failed DNS resolution. Local sources were reconstructed from branch
content. Selected critical Git blobs matched exactly; not a clean
checkout. The local material test used the reduced fixture; the final
registered script adds the equivalent default and --extended option.

Actual isolated run and interpret results:

- Primitive topology: 24 successful runs, 500 vertices and 864
  triangles across routes, 22 refusals, exact printed coordinates and
  topology. Independent signed volume, directed edges and Euler checks.
- Materials: 14 configurations, 224 samples, 1120 values, 16 refusals;
  maximum absolute discrepancy 5.773159728050814e-15 against the
  independent Python oracle; exact route output. The full 448-sample
  run route passed; interpreter exceeded the local command deadline.
  The reduced case covers all configurations and both routes.
- Procedural scene: 16x12 two frames, 10 PNGs byte-identical across
  run and interpret and equivalent independently authored explicit
  geometry; solid versus textured beauty differs, all four semantic
  maps unchanged. Four no-write refusals.
- Film composite: 720 exact channel values, five identical PNGs
  between routes, four refusals.
- Film masks: 36 cases, 1260 exact binary pixels, eight refusals.
- Film repair: 18 cases, 3780 exact channel values, four refusals.
- Film finishing: 14 renders, 2646 exact channel values, exact neutral
  fallback, 12 refusals. Independent direct 2-D reference against
  separable NEX filtering.

Total explicitly compared film values: 7146 RGB channels and 1260
binary mask pixels. The seven isolated suites produced 70 invalid-input
refusals across both routes. These numbers are fixture-specific,
not accuracy or perceptual quality comparisons against other systems.

The actual 96x64 single-frame procedural-film-study.json render and
film-finish.json output were created using NEX with no external
image generator. SHA256 beauty:
7df724aa87807bd55f7a9011a0da19ae97d4ee4ed0449bfb69be8bcf31c608aa.
Finished:
a03b88a8e5b582a89f3fd78b1cd5398477d81a299819f1778007ea850aef3819.
ID:
ca2f9a036575b3ef49ad03d83ede9d60e88478322794d09e8e20d1f3541549b2.
Depth:
0cc544f9add84f82997808e43b7ec749e876924bdcdf2a0a4607f2eca8e62d5e.

The sample is a small procedural demonstration, not a neural output,
frontier-quality claim, calibrated material or realistic lens model.
Full clean build and CI (Linux/macOS ARM64), native backend parity,
complete parent stack and visual quality comparison remain pending.
No changes to main, Codex Vision, neural default dispatch, goldens or
historical tolerances.
