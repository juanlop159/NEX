# Learned texture experts — isolated evidence

Parent #100 6bf880f56f9f4542b4daa461f62c28fe31b22ea3.
Frozen Linux AMD64 NEX 0.0.18 NEXBC1 executable SHA256:
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.
Reconstructed local tree, not clean compiler build. 23 new/modified
source and test blobs checked against local Git hashes; a formatting
difference in the constant solver was corrected to the tested bytes.
Prior oracle defaults unchanged (optional raw variance added).

## Actual local checks

- texture_gate_check.py: 54 central difference comparisons over
  both routes, max discrepancy 1.2282990596856891e-11; simplex
  control checked against a coarse grid; 1536 independent channel
  comparisons, 32 exact PNG pairs, six malformed-checkpoint refusals,
  exact protected pixels, preview and causal future mutation.
- texture_gate_optimizer_check.py: 56 independent values over both
  routes, max discrepancy 4.4408920985006262e-16, exact eight-update
  parity on a five-row numerical fixture. This is not full-dataset
  interpreter training parity.
- rgb_manifest_check.py: exact raster digest for differently encoded
  RGB8 PNGs, changed pixel detection and duplicate basename refusal.
- texture_gate_mesh_benchmark.py: actual run across three 16x16
  four-frame mesh families, two mixture modes, 36864 independently
  checked RGB/weight map values. Targets removed before inference.
- Domain benchmark: all three mode commands completed at 32 updates
  in run, the mode-1 regression invocation also passed. The combined
  test wrapper for all three was not separately executed. The
  exploratory mixed 128-update invocation exceeded local deadline.
  No full-domain interpret/native parity claim.

## Analytic study, 128 updates in run

1944 eligible training rows, 1944 held rows; 18 sequences per split.
Normalized display RGB MSE before final byte rounding:

    expert/model        train                 held
    candidate           .0031998772235433542  .0032005417352933426
    broad mean          .004782591268842999   .00501817650592338
    guided              .0021153729519457704  .002173082633090877
    fitted constant     .0014944719617786585  .0014794565003902393
    learned             .001092272087721849   .0010527701272330338

Fitted constant [0.031618265508880916,0.3025412303045304,
0.6658405041865887]. Learned held error 28.84% lower than constant
and 67.11% lower than candidate. Same output after splitting optimizer
module. Actual 128-update checkpoint SHA256:
769e4304b2ef7f53a04bf15a042a804b3c93d5d5f9bbdce98764ff7280e3538f.

## Renderer-domain transfer (the #100 renderer fixtures, not training)

RGB8 SSE on 86 eligible pixels per family, learned and constant fitted
on analytic training only:

    family     candidate     constant     learned
    checker    43056         22961        23648
    bands      41886         21570        34344
    marble     42206         32777        32923
    pooled     127148        77308        90915

Learned reduces candidate SSE 28.50%, but is worse than the fitted
constant and worse than the #100 guided-only control (61302). No
default promotion. The synthetic advantage does not generalize here.

## New separated domain study, 32 updates in run

Six renderer training variants (138 eligible rows) and four held
variants (187 eligible rows); distinct camera, texture, light and
noise settings. Analytic splits unchanged. Mixed mode repeats the 138
mesh training rows 14 times, for 3876 total training rows, 2082 unique
rows. Both constant and learned use the same selected training rows.
Held normalized RGB MSE before byte rounding:

    training      mesh constant       mesh learned
    analytic      .0011208556988564   .0010022124322095472
    mesh-only     .0012695164149894064 .001237051661197107
    mixed         .001178591955124171  .0011039674044672717

    training      analytic constant   analytic learned
    analytic      .0014794565003902393 .0011684433884662894
    mesh-only     .0015511793706189441 .0014971953232963838
    mixed         .0014938062915324033 .0012869150636772258

Held mesh candidate .002953066865136888, broad .001510292558531932,
guided .0017531444439647227. Analytic-only learning is best on this
new tiny held set; mixed training does not improve it. The two
renderer studies differ in scene parameters, resolution and rounding.
Do not interpret this as statistical superiority or a universal
domain strategy. More independent geometry/texture families and
measured temporal/visual quality are required.

## Cross-platform PNG audit

Independent #100 clean Linux report (#55 comment 7683485574) passed
all four test suites and reproduced errors but bundle hashes differ
from the reconstructed local run. This is unresolved, not proof of
raster difference. Added tests/rgb_manifest.py to hash raw PNG bytes
and decoded RGB24 separately, with a stable basename/dimensions/raster
ordered digest. It accepts the existing strict noninterlaced RGB8
decoder, not arbitrary PNG formats. Test fixture proves encoding
independence. Use identical filenames and exact source SHA.

For #100 reproduce creator_texture_fixture.nex 4 3, policy
radius_q1000 450, horizon 4, blend_q1000 1000, method 4,
threshold_q1000 180, then creator_texture_memory.nex 0.
Run from job directory:
    python3 /path/to/NEX/tests/rgb_manifest.py frame_*.png source_*.png support_*.png variance_*.png radius_*.png method_*.png

Actual frozen-runtime ordered decoded raster digest (30 files):
fb4bca404ab0bacf1f2c6ff8dcd8cb4065d2d1084045abc41c97ee344720c692
frame_000.png decoded RGB24 SHA256:
074bb9c471e2f0f0ea55766b50b44feea2f9a31b8bb1d499d97bb6c6fa97f998
frame_000.png file SHA256:
2c76d3ec008698c74154bf6017099e5b1f9ff4aab79320d4ea47ba81b17630ae
Compare clean exact #100 checkout output; use the new manifest
utility from a separate worktree. Do not modify #100 tested SHA.

## Claude Code / Codex handoff

Separate clean worktree at exact PR head. Fresh executable; record
source/executable SHA, exit, timings/RSS. Run:
    python3 -B tests/texture_gate_check.py /absolute/path/to/nex
    python3 -B tests/texture_gate_optimizer_check.py /absolute/path/to/nex
    python3 -B tests/rgb_manifest_check.py
    python3 -B tests/texture_gate_mesh_benchmark.py /absolute/path/to/nex
    python3 -B tests/texture_gate_domain_check.py /absolute/path/to/nex
Use --mode 0/1/2 separately for domain diagnosis. Compare full 128
analytic training with both routes if practical, retain timeouts.
First two tests registered in hosted driver; extended benchmarks
manual. #99 physical bootstrap, #98/#100 physical M4, #97/#100
decoded raster discrepancies, and #55 full clean CI still pending.
No main/default/Vision changes. No frontier image/video quality claim.
