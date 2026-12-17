# Fused VAE normalization and spatial addressing

The candidate fuses the final GroupNorm affine pass with SiLU for residual blocks and final RGB preparation. Global mean and population variance retain the original two passes and accumulation order. Each normalized value still has the previous absolute range check before activation. The standalone normalization path is retained for attention and diagnostics. Fusing avoids one full intermediate normalized tensor and a separate activation traversal per call; it does not change weights, activation formula, or arithmetic order. The production FLUX.2 decoder geometry has 29 such calls (two mid residual blocks, twelve up-block residual blocks, one final normalization). This is an analytical materialization count, not measured memory or latency.

Nearest-neighbor upsampling and latent unpatchification now resolve source and destination tile references and pixel offsets once per pixel rather than once per channel. Input and output tile layouts, channel order and batch-statistic arithmetic are unchanged.

Independent author-side Python reproduction compared old/separated and new/fused algorithms on six fixed and 128 deterministic generated geometries: 154258 normalization/activation values, 617032 upsample values, and 617032 unpatch values, 1388322 total, all binary64 bit-identical in that reproduction. This is not an execution of native NEX or a real pretrained render. The native focused test uses independent reference equations and covers constant and rectangular tensors, variable groups, partial tiles, input preservation, and invalid affine/group refusal on both run and interpret routes.

The paired native benchmark uses two geometries and one/four repeats. All warm-ups and timed runs are validated against a dense reference, including sampled repeat checksum and complete final outputs; paired separated/fused outputs must match. It records all samples, medians, source and executable hashes, platform, and maximum absolute errors. It is process wall time, including launch and serialization, not isolated kernel timing or peak RSS. Run:

    python3 -Bu tests/flux2_vae_norm_benchmark.py /absolute/nex --out /new/report.json

Linux and Apple Silicon CI preserve the report for the exact candidate. The earlier patch/key cache tests and full decoder and composed pipeline tests remain required. The author environment cannot resolve github.com for a source checkout and has no NEX or Rust executable in PATH. No native speedup, actual memory reduction, Rust win, image-quality or main-integration claim is made.
