# Texture-aware material memory — isolated evidence

Parent #98: 75624818088d64ab11ef97106fdf2a9c7aa35752.
Frozen Linux AMD64 NEX 0.0.18 executable SHA256:
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.
Local reconstructed runtime tree, not clean build. All 15 new code,
test and example Git blob hashes matched local files.

## Independent output checks

texture_memory_check.py: complete run route passed. Interpret route
was split due local command deadline: --start 0 --stop 6,
--start 6 --stop 11, and --tail-only. All 11 case bundle hashes
match run, 264 PNGs per route (6336 channel comparisons per route,
12672 combined, excluding repeated tail). Both routes verified
no-write preflight, exact preview, earlier-frame invariance after
changing future RGB and observation masks, protected bytes and
six malformed-input refusals each. The combined command timed out;
no claim it completed as one process. Run bundle SHA256:
0655fbf49a8245cd74e815e4544d77b34f216f05780ede334bdcc6a5f5e8554f.

texture_fixture_check.py: both routes passed, 21 byte-identical fixture
files, 30 exact restored PNG pairs, 6480 independent output channel
comparisons; target images explicitly deleted before restoration.
Restored bundle SHA256:
ef0e99774fdf0707dba7085c120a5120b54c1c2c43d29b22c3264f83978d902f.

## Exploratory and held synthetic textures

108 exploratory configurations across four families and phases 0..2
were measured while developing policies 1..4. Policy 5 was specified
before measuring phases 3..5 and two additional texture families.
The frozen held study uses 18 five-frame 6x6 sequences, six families,
three phases each, eleven policy/blend configurations, 198 runs.
Fixed radius .45, horizon 4, chromatic threshold .18. Candidates
and observations are perturbed analytic renders; not pretrained or
neural-generated images. Metric is pooled RGB8 squared error across
all 5832 eligible channels per policy, including unsupported samples.
Edge subset is 2304 channels at horizontally adjacent target-red
differences greater than 35 bytes; target labels only used for metrics.

    method blend    pooled SSE   edge SSE   recovered pixels
    0      0        1213728      489352     0
    1      500       861893      612689     1944
    2      500       762075      492015     1944
    3      500       757705      490867     1944
    4      500       910121      382047     1521
    5      500       711435      409229     1706
    1      1000     1903022     1651616     1944
    2      1000     1746995     1391760     1944
    3      1000     1728118     1385117     1944
    4      1000      824089      357975     1521
    5      1000      664039      470693     1706

Policy 5 full blend reduces pooled error 45.29% versus candidate;
policy 4 full blend has lower edge error but worse global error.
The held phases are not independent real-world scenes. The constant
and affine families prefer averaging; sharp checker/ring families
prefer guidance, and the sinusoidal family benefits from compact
nearest filtering. No global default selection.

## Renderer-derived tests

Three scenes use the existing mesh example with 16x16 resolution,
four frames, moving/rotating surfaces and lights; material texture
kind 1 checker, 2 bands, 5 marble, period 350 mm. Candidate RGB8
perturbation 18 bytes sinusoidal in eligible pixels, 2 bytes in
admitted historical observations. The renderer target files are removed
before restoration; target bytes held separately only for metrics.
All three independent per-family invocations passed, 33 configurations,
792 actual PNG files with 608256 independently compared output
channels in run. Each has 86 eligible pixels (258 across all scenes).
This is a procedural-render corruption study, not natural video.

    method blend   checker SSE   bands SSE   marble SSE
    0      0       43056         41886       42206
    1      500     61754         53638       40657
    2      500     70250         60202       31942
    3      500     70068         60102       31901
    4      500     22549         20901       28075
    5      500     25981         30885       29852
    1      1000   175737        179864       99774
    2      1000   228695        227143       83648
    3      1000   229579        227237       82723
    4      1000    15830         13226       32246
    5      1000    52934        100535       59268

Pooled candidate SSE 127148; guided full 61302 (51.79% reduction);
guided half 71525; adaptive full 212737 (67.31% increase).
Guided full recovers 178/258, with abstention contributing to error
control. In contrast to the analytic family study, adaptive full
fails this larger renderer test. No default promotion, no visual
quality or commercial-generator superiority claim.

## Validation commands

Use exact PR head and freshly built executable in separate worktree:
    python3 -B tests/texture_memory_check.py /absolute/path/to/nex
    python3 -B tests/texture_fixture_check.py /absolute/path/to/nex
    python3 -B tests/texture_family_benchmark.py /absolute/path/to/nex --jobs 2
    python3 -B tests/texture_mesh_benchmark.py /absolute/path/to/nex

The first two are registered in hosted regressions; extended studies
are opt-in to avoid further slowing full conformance. Use --route,
--start/--stop or --tail-only and --family to diagnose timeouts.
Record source/executable SHA, exit status, wall time, peak RSS,
per-family and regional metrics. Preserve all failures and negative
results. Clean build/native/macOS/parent-stack validation pending.
Next: learned mixture of candidate, guided and unguided texture
experts trained on separate scene families, evaluated against fixed
and fitted baselines under mismatched lighting and material sampling.
