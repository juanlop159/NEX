# Persistent material fields — isolated validation

Parent #101: c6d83e8cc530398fafb3ef75697fcfd9c1a1a8d6.
Local frozen Linux AMD64 NEX 0.0.18 executable SHA256:
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.
Reconstructed runtime tree, not a fresh compiler build. All 22
new code, test and example files matched their remote Git blobs.

Actual local checks:
- texture_field_check.py: 7 policies, 4032 independent output
  channel comparisons per route, 84 PNG pairs matched through
  per-case bundle hashes. Run complete; interpret split 0..3,
  3..7 and tail-only because complete invocation timed out locally.
  Exact preview, future-frame mutation invariance, unsupported
  bytes unchanged, four invalid policies refused per route.
- material_field_check.py: 1284 independent values (132 coefficient
  comparisons and 1152 RGB channel comparisons), maximum coefficient
  difference 6.3532859867682957e-13 versus pivoted elimination,
  identical checkpoint and PNG between routes, render after
  deleting samples, ten invalid operations refused.
- material_field_mesh_check.py: ten PNG pairs match both routes
  and unchanged parent renderer using independently baked tile,
  preview exact, six invalid policies refused. This checks the
  integration, not artistic superiority.
- texture_field_benchmark.py --jobs 4: complete 144-case run
  benchmark passed with the exact frozen totals below.

## Held texture fixture study

Same six analytic texture families and three held phases as #100.
18 sequences, all 1944 eligible pixels / 5832 RGB channels counted
per policy. Radius .45, horizon 4, ridge .001; fixed basis or
chronological selection, 50% or full blend. Pooled RGB8 SSE:

    basis      blend     recovered    SSE        successful fits
    candidate  0         0           1213728    0
    affine     500       1944         882767    108
    affine     1000      1944        1930232    108
    quadratic 500       1944         901670    108
    quadratic 1000      1944        1979434    108
    Fourier   500       1296        1066358     72
    Fourier   1000      1296        2253610     72
    select    500        288        1084532     16
    select    1000       288        1051470     16

Affine half blend reduces SSE by 27.27%, but the previously
measured #100 adaptive full policy remains better on these fixtures
(SSE 664039). Full fixed basis reconstruction worsens global SSE,
especially checker/ring textures; higher feature count is not
automatically better. Chronological selection avoids many bad fits
but covers only 288 of 1944 eligible samples. It reduces pooled
error 13.37% at full blend. The two smooth families have full
affine SSE 442 (constant) and 418 (affine) respectively, but
discontinuous patterns fail. No policy promotion. These are
synthetic controlled restoration experiments, not generalization
to natural images or commercial model quality.

## Persistent atlas demonstration

Actual NEX trained 66 coefficients from 144 explicit albedo
samples, produced a 1187-byte checkpoint and rendered a 128x128
PNG (16384 pixels) directly from the field. On this analytic
mixed-frequency function, RGB MSE to the exact continuous target:
nearest sample .0011774327761782863; fitted RGB8 atlas
.0000013016608269995018. The target function is deliberately in the
basis family; this is an interpolation demonstration, not evidence
of generic image super-resolution or photorealistic synthesis.
Training points all lie at z=0; extrapolation in z is unverified.

SHA256:
material-field.json
44acc70d93cbb158ce6d457a254620553a6e2827ed2e0932bbd33d3f5a3307de
material.png
08c638bb1185b55538c9cbf1bab58c62ae84d66f744ea4e5724b5f44186729ce
material-samples.json
6f09b00af7706524bceed1ed4767815e3761eb171980cab70a8660057976da76

A separate actual NEX invocation used this trained model as a 32x32
tile on the three-frame mesh-transfer example. The independent
mesh integration test used an explicit affine checkpoint and smaller
8x6 tile; all five output passes verified in both routes.

## Integration snapshot

#55 exact cd711f13d7ffc85dcfc2abb2a6eb37424b5b739a Linux
conformance job successful, including fixed point, native VM without
Go host and package check; Apple Silicon cancelled, not passed.
See #55 comment 7684129192 and run 49029401206.
#101 independent clean Linux build and all focused tests reproduced
including domain studies; full 128-update interpret stopped after
105 seconds, not a numeric failure. #100 30-file fixture decoded
raster digest matched exactly; PNG byte encoding differs. This
resolves only that raster fixture, not the 264-file bundle, #97
or M4. See #55 comment 7683992736.
No main merges or tolerance changes. #99 physical bootstrap,
#98/#100/#101 physical checks, #97 RGB audit, exact #55 Apple Silicon
and full stacked conformance remain outstanding unless newer reports
explicitly close them.

## Validation handoff

Build exact new PR head in separate clean worktree:
    python3 -B tests/texture_field_check.py /absolute/path/to/nex
    python3 -B tests/material_field_check.py /absolute/path/to/nex
    python3 -B tests/material_field_mesh_check.py /absolute/path/to/nex
    python3 -B tests/texture_field_benchmark.py /absolute/path/to/nex --jobs 2

First three registered in hosted driver. For diagnosis use
--route interpret --start 0 --stop 3, then --start 3 --stop 7,
then --tail-only. Record exact SHA, executable hash, exit,
wall-time and RSS, individual PNG and decoded raster hashes.
Do not convert isolated frozen-runtime parity into native or
clean-build certification. Next priority: independent texture
families with stronger high-frequency features, multichart coverage,
and confidence-tested field/guide combination; retain negative
results and assess perceptual/temporal quality separately.
