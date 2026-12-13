# Isolated mesh cinematic renderer evidence

Parent: semantic-scene-renderer PR #82, exact 530b01b37fbeb06543d93a381511d87859430ff2.
Runtime: frozen Linux AMD64 NEX 0.0.18, artifact 16617547341.
Executable SHA-256:
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.

The local source reconstruction was checked against exact Git blobs:
all 14 initial new NEX files matched; the later geometry and
visibility changes matched returned blob hashes, and 10 final
pose/bounce/history/transport/oracle blobs matched fetched hashes.
Full Git clone remains blocked by DNS, so this is not a clean
checkout or a clean-build CI pass.

Actual isolated NEX execution:

- 24x16 two-frame base mesh: 10 PNG files byte-identical between
  run and interpret. Independent unaccelerated geometry oracle
  matched 18432 channel values exactly across the two routes
  (ID, depth, normal, motion). Beauty is route-parity evidence,
  not an independent reflectance/color oracle.
- 8x8 one-frame fixture: 1-sample and 4-sample/AO modes each
  yielded 5 byte-identical PNG files across routes. Beauty changed;
  semantic passes remained unchanged.
- 16 invalid input refusals across routes (duplicate ID, degenerate
  triangle, invalid face index, zero roughness, invalid sample count,
  fps, work budget, camera). No PNG written.
- Rotated 24x16 two-frame fixture: 18432 additional independent
  geometry channel comparisons exact; 10 PNG files identical
  across routes, two out-of-range yaw refusals. Explicit zero yaw
  was byte-identical to legacy translation and the previously
  captured base render remained unchanged.
- 8x8 secondary illumination: disabled and enabled five-pass PNG
  sets matched across routes, disabled matched the baseline;
  enabled altered beauty only. Two invalid strength refusals.
  No independent global illumination or energy-conservation claim.
- 16x12 two-frame rotated history: 12 PNG files exact across
  routes, first-frame history zero. Independent pixel transport
  oracle at 100 mm tolerance matched output and repair mask:
  11 reused, 181 repair, 53 depth rejections among otherwise
  reusable same-ID samples. Both PNG files exact across routes.
  This deliberately small fixture is not a general reuse rate.
- Additional 128x96 single-frame render with two yaw angles:
  beauty SHA-256
  efe669df6517b2f9b0f3b2740294bf672d82e76f94e93d7c34ac930c755ad4ca.
  Rendered directly by NEX; no external image generator.

The original combined supersampling runner exceeded the local
40-second deadline; the reduced 8x8 AA fixture passed. Tests were
executed in separate local invocations, not a full clean-repository
suite. The final registered scripts include additional preflight,
preview and invalid-tolerance assertions not all separately executed
after the last source change. Full exact-SHA CI on Linux and macOS
ARM64, native parity, and independent image quality remain pending.
No claim of production rendering, frontier image/video equivalence,
or speed superiority. No changes to main or Codex Vision.
