# Native FLUX.2 resource plan and convolution indexing

The read-only planner uses the same convolution and attention scheduling functions as the decoder, including cache eligibility and row caps. It does not open checkpoint files, allocate feature maps, render, or measure timing. Run from the checkout:

    nex run tools/creator_flux2_plan.nex 8 8 32 64 64 0 1 1

Arguments are patch height, patch width, input tile, spatial tile, output panel, backend (0/1/2), profile (0 synthetic, 1 original FLUX.2 geometry), and cache permission (0/1). The version-2 output array contains twelve exact logical counts in order: convolution calls; convolution MACs; attention MACs; convolution weight elements; convolution GEMM calls; attention GEMM calls; patch elements gathered without cache; patch elements gathered with selected schedule; key elements transposed without cache; key elements transposed with selected schedule; maximum single patch/key cache payload in numeric slots; maximum grouped packed-weight payload in numeric slots. Neither payload value is total working-set memory or RSS. Counts exclude other arithmetic, copies, validation, bias reads, metadata and physical disk I/O. Backend selection does not assert runtime availability.

Seven geometries, both cache permissions, were compared using a separate JavaScript implementation of the formulas and explicit window enumeration: 154 integer fields matched. The committed Python independent oracle also reconciles logical MAC totals with the existing staged work planner; it is wired to native run/interpret tests. Native execution remains pending. Historical original-profile calculations before grouped-weight scheduling:

| Output | Tile/panel | Convolution MACs | Attention MACs | Patch elements before/after |
| --- | --- | ---: | ---: | ---: |
| 64x64 | 32/32 | 19384565760 | 4194304 | 610043904 / 607801344 |
| 128x128 | 64/64 | 77538263040 | 67108864 | 1229529088 / 1225342976 |
| 256x256 | 128/128 | 310153052160 | 1073741824 | 2496823296 / 2496823296 |
| 512x512 | 256/128 | 1240612208640 | 17179869184 | 9987293184 / 9987293184 |

At the larger profiles the original bounded patch/key caches are not admitted. The later grouped-weight strategy below addresses part of that limitation without changing the full-image cache threshold.

The convolution executor now packs weights in feature-major nested loops and resolves each destination tile and pixel offset once per row, instead of computing quotient/remainder and calling the pixel setter for every channel. Checkpoint ordering, actual GEMM shapes, accumulation, bias and output layout remain unchanged. Direct native diagnostics compare the two layout formulas, including untouched output elements and partial tiles. Independent JavaScript reproduction over 256 deterministic cases matched 2,017,260 binary64 values exactly (1,277,440 packed weights and 739,820 output values, including sentinel-preserved positions). Not native execution, measured speed, actual RAM or proof of Rust superiority.

CI checks the plan, previous decoder tests and full conformance on Linux and Apple Silicon. Source checkout DNS is unavailable in the author container; no native binary is present. Keep research draft until exact-head and upstream gates pass. No main, tolerance or golden changes.

## Regional reuse via bounded weight groups (version 2)

When full-image patch caching is not admitted, the executor can retain groups of equal-width packed output-channel weight panels, with at most 1,048,576 numeric weight elements (8 MiB raw binary64 payload, excluding temporary raw reads and other live arrays). Each spatial query window is gathered once per group rather than once per output-channel panel. A shorter tail panel is executed separately with its original row cap. Single-panel and over-budget groups fall back to the original path. Full patch-cache admission takes precedence. Each individual weight panel is still read once; GEMM shapes, the per-output accumulation order, and bias addition are unchanged. This is a bounded working-set tradeoff, not an RSS guarantee.

Independent JavaScript execution compared direct and grouped paths on five convolution geometries, 18,068 output components exactly equal, with identical logical weight reads and GEMM counts. Two cases exceed the 262,144-element full-patch-cache limit. The 32x32, 32-input/5-output channel, 3x3, tile 32, panel 2 case gathers 884,736 versus 589,824 patch elements and is also a new native test with a distinct short tail. The independent plan enumeration matched all 168 integer fields for seven geometries and two cache permissions.

| Output | Tile/panel | Patch elements without reuse | With selected schedule |
| --- | --- | ---: | ---: |
| 64x64 | 32/32 | 610043904 | 117919744 |
| 128x128 | 64/64 | 1229529088 | 471678976 |
| 256x256 | 128/128 | 2496823296 | 2141519872 |
| 512x512 | 256/128 | 9987293184 | 8566079488 |

For the last profile this is 1,421,213,696 fewer logical patch elements (~14.23%), with at most 589,824 retained packed-weight elements (4.5 MiB raw payload). The convolution and attention MAC counts do not change; no latency, throughput, physical I/O or Rust advantage is asserted. Native exact-head tests remain queued. The diagnostic marker is now NEX-FLUX2-PLAN/2 because of the additional field. Existing research-only version-1 outputs are historical.

## Virtual nearest-neighbor convolution (version 3)

The decoder now directly gathers from the smaller feature grid in all three nearest-neighbor 2x upsampling convolutions. Padding is checked against the expanded logical grid before mapping each in-bounds coordinate to the source pixel. Direct, full-patch-cache and grouped-weight schedules retain their original GEMM shapes, checkpoint read order within each schedule, and per-output accumulation. The virtual path checks both physical and logical shapes; it avoids a full expanded input allocation, not the output or convolution patch workspace. The existing materialized helper remains available as a reference.

Independent JavaScript reproduction over 65 deterministic geometries matched 599,464 patch values and 62,420 convolution outputs exactly (661,884 total). The focused native test additionally compares all patch values and actual convolution results on scalar and optional Vision hosts, with immutable source and checkpoint checks, cache permission on/off, and boundary cases. No native execution or real image render is claimed.

The diagnostic marker is now NEX-FLUX2-PLAN/3 with fourteen fields; the first twelve are unchanged. The two appended fields count cumulative avoided expanded-input elements and the maximum single avoided expanded-input element count. These counts are independent of cache permission. For the original 512x512 profile, the three avoided intermediate tensors contain 8,388,608, 33,554,432 and 67,108,864 elements: 109,051,904 elements total, or 832 MiB of cumulative raw binary64 payload. The largest individual tensor is 512 MiB raw payload. This is neither measured peak RSS nor a guaranteed RSS saving; no changes in MAC or GEMM counts, no performance claim, no main merge.

## Private residual reuse and group routing (version 4)

Residual blocks reuse their private freshly allocated convolution result as the destination of residual addition. The bottleneck attention projection reuses its own private output, while preserving left/right operand order. Both operands are checked before mutation. Shared input tensors are not modified; this is a caller-owned scratch contract, not a general alias-safe in-place API. The allocating reference remains available. No GEMM shapes, weights, tolerances or golden outputs change.

Group normalization precomputes a channel-to-group map of at most 512 numeric slots and tracks the channel index across each tile, eliminating per-element quotient/remainder group calculations across three passes. Global statistics and floating-point accumulation order are unchanged. A native diagnostic retains the historical element-wise routing for exact comparisons; an independent Python reference checks spatial and normalization outputs. Native execution remains pending.

The host-side reproduction `python3 -B tests/flux2_vae_owned_map_reference.py` matched 1,236,644 binary64 comparisons in 128 seeded geometries: 414,612 mean/denominator/activation values and 822,032 residual comparisons for both ownership directions. It was executed in the author environment with identical formulas and seed; this is not NEX execution or timing. The native focused tests additionally check input preservation, invalid input refusal and both execution routes. The version-4 plan appends two fields for cumulative avoided residual-result elements and maximum single avoided residual-result size. At the 512x512 reference profile 15 materializations of 188,743,680 elements are avoided, equivalent to 1,440 MiB of cumulative binary64 payload, largest single result 256 MiB. These figures are not measured peak RSS, physical traffic, or latency. The previous virtual-upsample 832 MiB cumulative payload is a distinct operation count; do not interpret their sum as simultaneous memory saved.

CI gates the exact candidate on Linux and Apple Silicon. Direct git checkout still fails to resolve github.com in the author container; NEX and Rust executables are absent. No actual generation with pretrained weights, speed advantage or main integration is claimed.
