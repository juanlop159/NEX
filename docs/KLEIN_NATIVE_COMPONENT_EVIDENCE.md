# Native Linux evidence: Qwen valid-prefix and packed projection

The author recovered the already-published Linux runtime artifact
16726717902 from successful GitHub Actions run 49064867632. The
extracted binary reports NEX 0.0.18 / NEXBC1 and SHA-256
63c9bb650cb809fa8c646cfb023d44993959f96bfb0a50319e7a2f82cba2b854.
This is an earlier audited runtime, not a build of the current PR.

The recent NEX library and test sources were reproduced from GitHub
and checked against exact Git blob identities before execution.
The native Qwen context dependencies include:
- lib/qwen3_context_weights.nex 903a19c41d19ec1eddbdd51212be51297ba1081a
- lib/qwen3_context_attention.nex 1bf6df875ed4e315d8c9660c927f6efbc9251e17
- lib/qwen3_context_encoder.nex ba919a96c0f02ab0e01cfa193e470b1ce17413fa
- tools/creator_qwen_context.nex 097cb20bbd64b297f7f5dc81524d3a3ccc085b1f
- lib/json.nex 2ff299c4617d190525625bbe704ef9edc4bbf640
- tests/qwen_context_oracle.py a2c9ddef92e8c837753bf3bd623ed2ff3c4f33f6
- tests/qwen_context_check.py 8f7ba1f5fc7b878e56b07397f1bc398169519b65

## Executed native tests

    python3 -B tests/klein_native_packed_projection_check.py /absolute/nex --route run
    python3 -B tests/klein_native_packed_projection_check.py /absolute/nex --route interpret
    python3 -B tests/qwen_valid_prefix_check.py /absolute/nex --route run
    python3 -B tests/qwen_valid_prefix_check.py /absolute/nex --route interpret --quick

Both packed projection routes passed, with 210 component comparisons
each, exact independent dyadic reference and identical original/packed
stdout. The entry blob is 6ed2a6fab0ad87e01940483384555ea302cc8ed7;
test blob a941103a86742877e33e12329dbfef5a3d4c72b5.
The projection sources match
lib/modern_flow_feature_major.nex 1ee80269ef5c3ca032c504c68af39e75ddf530d4
and lib/modern_flow_tiled_projection.nex 297fb252ab56db04c5e6a56e478324d735dca0e7.

The Qwen run route passed the full 15-case scalar matrix (30 processes,
2700 component comparisons against the dense oracle), preserving
identical baseline/prefix stdout for each case. The original test blob
was 1bcad0db311db886abdcb897b478be6749445684.
The interpret quick route passed the three representative cases
(valid/tile 1/5, 3/2, 5/1), six processes, 540 components, maximum
absolute error 1.3183898417423734e-16 and exact baseline/prefix stdout.
The updated diagnostic blob afb344063081e321ece10ed3e52231dca71bcc84
was checked and executed directly. CI still uses the full matrix;
the quick option does not replace the promotion gate.

All checks use synthetic BF16 weights, scalar backend 0 and an earlier
Linux runtime. The tests establish actual native numerical behavior
of these components, not a complete current-commit build, original
publisher checkpoint inference, image quality, or measured model
throughput. Full Linux and Apple Silicon conformance, integrated
stage/PNG gates and original licensed weight inference remain required.
