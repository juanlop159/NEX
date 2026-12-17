# Qwen CPU shared causal panels

The previous backend-2 causal route evaluates a rectangle over all
valid keys for each query panel, then masks the future before softmax.
A key beyond the last visible position of an entire query panel is
not needed by any row of that panel. The new NEX plan caches smaller
transposed K and V prefixes once per grouped-query K/V head, and
reuses them for all four associated query heads.

The initial policy is deliberately narrow: 512 total queries,
256..512 valid keys, d=dv=128, token tile 32, four query heads per
K/V head. Other shapes retain the existing rectangular route.
The additional cached payload is capped at 1,048,576 binary64
elements per group; a panel that cannot fit retains the original
full K/V references. Caches are private, read-only and not persisted
between jobs or layers. The plan validates source shapes and finite
values. All queries and all permitted attention keys remain; masks,
positional encoding, weights and tolerances are unchanged. This
is an experimental optimization within backend 2, not a new default
backend, precision change or GPU implementation.

## Evidence and selection

Linux previously audited NEX 0.0.18 binary from artifact 16726717902,
SHA-256 63c9bb650cb809fa8c646cfb023d44993959f96bfb0a50319e7a2f82cba2b854.
The archive checksum and dependency Git blobs tensor.nex,
cpu_attention.nex and cpu_causal_attention.nex were checked against
the preceding research branch.

First tested a per-query-head crop. A 128-token, 64-wide example
was slower (median ratio old/new 0.798) despite fewer nominal MACs.
That variant was retained only as a diagnostic control. Reusing
the crop across four query heads gave the following alternating
three-trial run medians (including process startup, preparation
and printing output; all compared output lines identical):

| Queries / valid / head width | Rectangular | Cached panels | Ratio |
| --- | ---: | ---: | ---: |
| 128 / 128 / 64 | 0.421870 s | 0.448337 s | 0.941 |
| 256 / 256 / 128 | 1.963092 s | 1.565574 s | 1.254 |
| 128 / 64 / 64 | 0.355693 s | 0.342256 s | 1.039 |
| 512 / 512 / 128 | 6.341935 s | 4.696997 s | 1.350 |

The last benchmark raw trials:
rectangular [6.569216933,6.304771394,6.341935326];
cached [4.681957795,4.696997108,4.725057407].
The explicit grouped experiment source blobs before adding the
automatic selection policy were 892c22d7d1d5658498148c1fe0bcbe5fe384a2b7
and db52e04b6c8f25a5fa2a89a7f0607947cf5505bb.
The final selected policy also ran at 512/256/128, one control
and one cached execution, 5.201269489 versus 4.557681643 seconds,
identical output. Do not interpret that single pair as a robust
benchmark.

Final standalone source Git blobs matched and executed:
- lib/cpu_causal_panel.nex cf179a058291cf881768075c2913c9b29a19f80d
- tools/creator_cpu_causal_group_check.nex 353f37523f8d84e31b751f55d8719c0ff5a78157
- tests/cpu_causal_group_check.py 5e6105c07b066d6803a4ac65096b2756f5a6ea07

    python3 -B tests/cpu_causal_group_check.py /absolute/nex

Both run and interpret passed 2,712 components each, independent
dense fsum oracle error at most 1.6653345369377348e-16, zero
rectangular/cached difference on these fixtures. Budget zero,
partial budget, full budget, policy-disabled small shapes and
invalid budget refusal were checked. These are synthetic kernel
tests on a prior runtime, not current-build full Qwen inference.

## Work census

At 512 queries and 512 valid keys, 32-query panels execute
139,264 query/key pairs instead of 262,144 per head, a 46.875%
reduction in nominal QK and PV MACs. Across the 27 tapped layers
and 32 query heads, head width 128, this saves 27,179,089,920
MACs; 1,755,316,224 masked MACs remain inside panels. The cache
payload is 983,040 doubles (7.5 MiB) per K/V group, excluding
runtime overhead, full context and other live tensors. At 256
valid keys, executed pairs are 102,400 instead of 131,072 and
extra payload is 229,376 doubles. The work planner counts actual
executed rectangular panel columns and incorporates the original
job's Qwen tile. Independent per-row census passed 7,680 cases
against exact planner blob aacf10b1bfc7bf25558ac376c92f59ba4d27b629.
These are logical arithmetic counts, not elapsed time or peak RSS.

CI includes the independent census, native group test, and the
actual Qwen production tiled dispatcher at valid lengths 255, 256
and 512. The complete dispatcher, current exact build, Apple
Silicon, original model weights and full image pipeline remain
pending CI; no merge to main, no changes to historical goldens or
numerical tolerances. No claim of pretrained image quality.
