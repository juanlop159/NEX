# Native FLUX.2 resource plan and convolution indexing

The read-only planner uses the same convolution and attention scheduling functions as the decoder, including cache eligibility and row caps. It does not open checkpoint files, allocate feature maps, render, or measure timing. Run from the checkout:

    nex run tools/creator_flux2_plan.nex 8 8 32 64 64 0 1 1

Arguments are patch height, patch width, input tile, spatial tile, output panel, backend (0/1/2), profile (0 synthetic, 1 original FLUX.2 geometry), and cache permission (0/1). The output array contains eleven exact logical counts in order: convolution calls; convolution MACs; attention MACs; convolution weight elements; convolution GEMM calls; attention GEMM calls; patch elements gathered without cache; patch elements gathered with selected schedule; key elements transposed without cache; key elements transposed with selected schedule; maximum single cache payload in numeric slots. The last value is not total working-set memory or RSS. Counts exclude other arithmetic, copies, validation, bias reads, metadata and physical disk I/O. Backend selection does not assert runtime availability.

Seven geometries, both cache permissions, were compared using a separate JavaScript implementation of the formulas and explicit window enumeration: 154 integer fields matched. The committed Python independent oracle also reconciles logical MAC totals with the existing staged work planner; it is wired to native run/interpret tests. Native execution remains pending. Representative original-profile calculations:

| Output | Tile/panel | Convolution MACs | Attention MACs | Patch elements before/after |
| --- | --- | ---: | ---: | ---: |
| 64x64 | 32/32 | 19384565760 | 4194304 | 610043904 / 607801344 |
| 128x128 | 64/64 | 77538263040 | 67108864 | 1229529088 / 1225342976 |
| 256x256 | 128/128 | 310153052160 | 1073741824 | 2496823296 / 2496823296 |
| 512x512 | 256/128 | 1240612208640 | 17179869184 | 9987293184 / 9987293184 |

At the larger profiles the existing bounded caches are not admitted. This exposes a real limitation rather than extrapolating small-fixture savings. High-resolution workloads need other strategies.

The convolution executor now packs weights in feature-major nested loops and resolves each destination tile and pixel offset once per row, instead of computing quotient/remainder and calling the pixel setter for every channel. Checkpoint ordering, actual GEMM shapes, accumulation, bias and output layout remain unchanged. Direct native diagnostics compare the two layout formulas, including untouched output elements and partial tiles. Independent JavaScript reproduction over 256 deterministic cases matched 2,017,260 binary64 values exactly (1,277,440 packed weights and 739,820 output values, including sentinel-preserved positions). Not native execution, measured speed, actual RAM or proof of Rust superiority.

CI checks the plan, previous decoder tests and full conformance on Linux and Apple Silicon. Source checkout DNS is unavailable in the author container; no native binary is present. Keep research draft until exact-head and upstream gates pass. No main, tolerance or golden changes.
