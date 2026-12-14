# Multichart material patches and resolution hierarchy — experimental

This is a bounded CPU material representation, not a trained neural
texture generator. Each chart has an independent regular 2-D grid;
the author supplies chart identities and coordinates. Input colors
are trusted linear albedo samples. No target image is required.

## Single-resolution field

In a fresh directory, write patch-samples.json with side (2..16),
charts (1..8), ids (1-based chart index per sample), xy_q1000 (two
coordinates per sample, each -1000..1000), rgb_q1000 (three linear
RGB values, 0..1000), and weight_q1000 (1..1000). Admit at most
1024 samples. The fitting code splats observations into the four
adjacent grid nodes with bilinear hat weights. Each node stores
weighted mean color, total mass, count and mean weighted RGB variance.
This is local moment estimation, not optimization of the globally
interpolated field. Distinct charts never share samples.

    nex run /path/to/NEX/tools/creator_material_patches_train.nex 0
    nex run /path/to/NEX/tools/creator_material_patches_render.nex 0 1 64 64 1000 2 10000

The first argument is -1 for preflight or 0 for output. Rendering
takes chart index, width, height, minimum node mass q1000, minimum
node count, maximum node variance q1000000. All contributing nodes
must satisfy those three gates. Otherwise return an invalid pixel
with zero RGB and zero coverage. Outputs patch-material.png and
patch-coverage.png. Atlas colors are linear RGB8, not color-managed
display RGB. A zero coverage pixel is unknown, not black material.
Coverage means that the numerical support gates passed, not that a
physical surface was observed at that point. No automatic UV
unwrapping, topology or extrapolation correctness guarantee.

## Multiresolution hierarchy

    nex run /path/to/NEX/tools/creator_material_pyramid_train.nex 0 3 3
    nex run /path/to/NEX/tools/creator_material_pyramid_render.nex 0 1 64 64 1000 2 10000 1

Train takes coarse grid side 2..4 and number of levels 2..3; each
successive side is twice the preceding side minus one. Each level
fits the same raw observations rather than its parent's predictions.
The checkpoint validates its nested model dimensions and chart count.
Render has the same gates as the single-level command plus policy
0 (finest only) or 1 (first admitted scale, finest to coarsest).
Outputs pyramid-material.png, pyramid-coverage.png and
pyramid-level.png (replicated integer level 1..3, zero unsupported).
A coarse-level fallback may smooth edges or introduce extrapolation
across a large chart cell. Compare error on common supported pixels
and coverage separately; do not equate more coverage with quality.

## Importing captured materials from PR #103

For each chart, preserve the material-samples.json and
material-capture.json from the same trusted mesh-transfer sequence
as capture_000-samples.json and capture_000-provenance.json, etc.
The numbering begins at 000. Configure patch-import.json:

    {"side":3,"before_frame":3,"horizon":3,"charts":[[1,1,0]]}

Each chart row is object ID, one-based face ID, axis (0 XY, 1 XZ,
2 YZ). Object/face pairs must be distinct; cutoff and horizon
must match each capture. Source indices must be positive, strictly
ordered per capture and globally unique. This consistency check
does not authenticate the captures or independently verify original
descriptor geometry and frame bounds. Projection is supplied by the
caller; unsuitable projection may fold a surface. All captures must
come from one source sequence, not unrelated jobs.

    nex run /path/to/NEX/tools/creator_material_patch_import.nex -1
    nex run /path/to/NEX/tools/creator_material_patch_import.nex 0

Import writes patch-samples.json and patch-chart-map.json.
The map preserves chart-to-face identities, axis, time boundary,
horizon and original sample indices. It is not a signed manifest.
Train or render using the two interfaces above. Keep original
capture files and the chart map alongside checkpoints; the field
checkpoint itself contains moments rather than provenance.
Multiple successful writes are not atomic.

## Isolated validation

Parent #103 a151a43601b01581cb9d81f1781005d75d9729a1. Frozen
Linux AMD64 NEX 0.0.18 binary SHA256
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.
Archive checksum checked. Local reconstructed source tree, not
clean build. All 16 new implementation and test blobs matched Git.
The local film_test_io reconstruction includes the independent
decoder and process helper, not an exact full checkout.

- material_patches_check.py passed both routes: 9216 independent
  RGB/coverage bytes, 8 PNG pairs, 8 refusals, maximum node-moment
  error 1.1102230246251565e-16 against dense hat-basis oracle.
  Off-grid unequal-weight observations included. Checkpoint-only
  render after sample deletion; invalid writes preserve outputs.
- material_pyramid_check.py --route run passed full 3/5/9 grid
  fixture: 6912 independent output bytes, 12 PNGs, 3 refusals.
  At the selected mass/count/variance gates, strict fine coverage
  0 of 192 for each chart; fallback 144 of 192 for each chart.
  Full combined invocation exceeded local 200-second command
  deadline. Smaller --small fixture passed both routes, 1152
  independent bytes, 12 exact PNG pairs, 6 refusals. Its coverage
  [strict chart 1, fallback chart 1, strict chart 2, fallback
  chart 2] is [0,16,0,0] of 16. No full interpret pass claimed.
- material_patch_import_check.py passed both routes: 18 samples,
  three projections, independent moments, exact provenance and
  checkpoints, eight refusal cases including duplicate source
  indices and mismatched capture cutoffs.
- Actual two-chart 64x64 demonstration has 3072 of 4096 admitted
  pixels on chart 2 at the tested thresholds; an intentional
  missing region remains unsupported. Hierarchy has 4820-byte
  checkpoint, selected level 2 on supported pixels. This is an
  illustrative analytic material, not a natural texture benchmark.
- Actual import of the 13 previously captured renderer observations
  from #103: 32x32 atlas via two levels 2/3, minimum mass .01,
  count 1 and variance .1; all 1024 numerical coverage gates pass.
  This very permissive gate on a uniform known material is not
  evidence of full physical surface coverage or detailed material
  reconstruction. Only run used for these two larger demonstrations.

#103 independent clean Linux build, both hosted routes and atlas
parity confirmed in #55 comment 7685104502. M4/native/full stack
and clean build of this candidate are outstanding.

## Validation handoff

Fresh executable in separate clean checkout; record source and
binary hashes, exit status, time/RSS and PNG/raster hashes:

    python3 -B tests/material_patches_check.py /absolute/path/to/nex
    python3 -B tests/material_patch_import_check.py /absolute/path/to/nex
    python3 -B tests/material_pyramid_check.py /absolute/path/to/nex --small
    python3 -B tests/material_pyramid_check.py /absolute/path/to/nex --route run
    python3 -B tests/material_pyramid_check.py /absolute/path/to/nex --route interpret

First two are registered in hosted CI; pyramid remains manual
pending extended interpreter latency. No default dispatch changes,
no merging to main. Future work: conservative coverage geometry,
high-frequency residual fitting, explicit chart transforms/seams,
and held texture/error vs coverage studies. Do not claim improvement
over previous methods without matched independent evaluation.
