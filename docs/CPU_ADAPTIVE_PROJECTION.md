# Adaptive activation-transposed CPU projections

For an OI checkpoint weight panel W and token-major activation X,
the existing backend-2 operation X W^T can equivalently compute
(W X^T)^T. The new NEX kernel prepares each activation tile once
and retains the original OI weights through the native GEMM. It
scatters the output-major product directly into the private
token-major destination. The weight-panel outer loop and file
read ranges remain unchanged.

The alternate route is selected only for backend 2, input width
at least 768, tile at most 64, at least four weight panels, output
width at least twice the token count, and a bounded aggregate
transposed activation payload of 4,194,304 binary64 elements
(32 MiB, excluding VM overhead). Every tile still obeys the
1,048,576-element array limit and every product the existing
50-million-MAC limit. It does not change model geometry, precision,
checkpoint format, or the default backend. The alternative remains
a heuristic, not a performance guarantee for all processors.
For nonselected backend-2 projections, a stride-based weight
transpose avoids per-element floor and modulo; the other backends
retain their prior implementation.

This can help wide text/image input projections. Narrow Qwen
head projections and FF windows do not necessarily meet the policy.
No reduction in disk reads or physical I/O is claimed; the original
and feature-major accumulation routes are unchanged.

## Executed evidence

Linux, previously audited NEX 0.0.18 runtime from artifact
16726717902, binary SHA-256:
63c9bb650cb809fa8c646cfb023d44993959f96bfb0a50319e7a2f82cba2b854.
The tensor.nex dependency blob fe15adee2f172736f680383b0a76b051b551263b
was verified. Exact executed NEX sources:
- lib/cpu_projection_pack.nex 1a357cbd353ba162dc3cda56cfb9c6bf0f3b8059
- tools/creator_projection_tile_check.nex 9cf996e7d2af2943585f591fdc9451da4cbd5554

An independent local Python driver executed both run and interpret
for four small rectangular shapes, dyadic and nondyadic values,
and three modes (weight transpose, activation transpose, adaptive).
There were 1,392 component comparisons per route. Maximum absolute
error versus independent fsum dot products 2.220446049250313e-15;
maximum observed difference between the two kernels zero. Dyadic
outputs matched exactly. The small adaptive policy retained the
weight-transpose route.

Alternating three-trial native run medians, including startup,
synthetic input/weight preparation, all tiles and output printing:

| Tokens / input width / outputs / tile | Weight transpose | Adaptive | Ratio |
| --- | ---: | ---: | ---: |
| 97 / 768 / 256 / 32 | 0.440593 s | 0.349258 s | 1.262 |
| 32 / 2560 / 256 / 32 | 1.148024 s | 0.625384 s | 1.836 |
| 33 / 3072 / 256 / 32 | 1.370307 s | 0.823368 s | 1.664 |

All six outputs for each geometry were identical. Each weight
panel contains 64 output rows. These are synthetic microbenchmarks,
not disk-backed checkpoint execution, full transformer throughput
or image generation speed.

## Reproduction and promotion

    python3 -B tests/cpu_projection_tile_check.py /absolute/nex --benchmark
    python3 -B tests/cpu_projection_range_check.py /absolute/nex

The committed Python harness reproduces the local diagnostic and
adds a positive policy case in ordinary CI. The range-backed test
writes actual tiny BF16 safetensors, checks a nonzero row offset,
tail tiles and panels, selection boundaries, immutable source bytes,
and exact independent dyadic outputs. It exercises the production
mft_project implementation as well as the original weight-transpose
GEMM loop. These committed full harnesses and the integrated
projection test are prepared, not yet executed in this author
environment. Current-candidate Linux/Apple Silicon CI, complete
image pipeline, and original pretrained inference remain pending.
No main merge, historical golden or tolerance changes.
