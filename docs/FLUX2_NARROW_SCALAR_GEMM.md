# Narrow scalar FLUX.2 convolution panels

Based on audited PR #154 head a9590e223dadd981f985bc2b6545c3ed8ceb9acc. Kalel confirmed synthetic FLUX.2 decoder, key cache, spatial and Qwen/Klein composition tests on Linux as documented in #154; large virtual-up and patch-cache cases still time out. The targeted scalar cases both have 1024 logical pixels, 32 input channels, 5 output channels, a 3x3 kernel, and panel width 2. The generic scalar GEMM repeatedly reads and writes an output array for every multiply-accumulate.

The narrow kernel handles output panel widths one through four. It validates the same input dimensions, finite range and MAC bounds as nt_matmul, retains the exact feature accumulation order, multiplies then adds without reassociation or skipped zeros, and writes each accumulator to the output array only after the last feature. The convolution-only dispatch uses it for backend 0 and width <=4 in direct, patch-cached, grouped-weight and virtual-upsample paths. Wider panels and backend 1/2 retain the historical mft_mm route. Attention, bias order, weight format, cache policies, planner counts, and production tensor reference are unchanged.

For either large diagnostic invocation, two complete convolutions each perform 1024*288*5 MACs. Explicit accumulator array writes in GEMM go from 2,949,120 to 10,240 (288x fewer), excluding zero initialization, bias scatter, fixture preparation, patch gathers and validation. This is a source-level count, NOT measured machine stores, RSS or latency. Arithmetic MAC count is unchanged. Additional local variables and branches may affect VM overhead. Broad panels remain an open optimization problem.

Independent Python reproduction with random seed 73641 was executed locally using the committed host formulas: 512 configurations, 21,420 binary64 output comparisons bitwise identical, 1,054,470 MACs per implementation. Native test covers one to four channels, varied dimensions, dyadic and non-dyadic inputs, exact equality with nt_matmul, unchanged operands, and shape/range refusals. CI retains the prior complete regression gates, original tolerances and original 180-second subprocess timeout. Optional case-index selection isolates the existing large cases without removing any cases from the default suite.

Diagnostic commands after sh build.sh (adjust BIN for host):

    python3 -B tests/flux2_vae_narrow_check.py "$BIN"
    python3 -B tests/flux2_vae_patch_cache_check.py "$BIN" --case-index 5
    python3 -B tests/flux2_vae_virtual_up_check.py "$BIN" --case-index 4

These last two are subsets, not clearance. Follow with full scalar and Vision suites, full conformance and Apple Silicon. Compare exact parent and candidate on the same host, with unchanged limits and no concurrent workload if possible. Keep failed and timed-out measurements. NEX and Rust executables are not available in the author environment; native candidate execution is pending. No claimed latency speedup, original-weight render, Rust superiority or main merge.