# Complete BF16 feed-forward integration evidence

This closes two previously unexecuted Linux component gates for
backend 2: the actual range-backed SwiGLU gate/up window, and
the complete fused feed-forward path through down projection and
residual accumulation. It is not a full Qwen/Klein/decoder or
publisher-weight inference proof.

## Runtime and source provenance

The previously audited NEX 0.0.18 Linux executable from artifact
16726717902 was used. SHA-256:
63c9bb650cb809fa8c646cfb023d44993959f96bfb0a50319e7a2f82cba2b854.

All transitive NEX sources were reconstructed or obtained from the
audited archive, then matched against Git blobs in candidate
e6cb136c8699566a85f03744c9c716518ffe1435:

| Library | Git blob |
| --- | --- |
| byte_bpe.nex | 03fa97242b01a3ffc0d1fab2d4780d18918759ad |
| online_attention.nex | 9addf1b732a118329fafe96d373fb6d7407664af |
| tensor.nex | fe15adee2f172736f680383b0a76b051b551263b |
| transformer.nex | 1dfdf7ad1bcb828d99d203e2a4c174eced4d85c5 |
| weights.nex | 5b6382179b775ee2b26c79cf2c294a530d32ff12 |
| range_weights.nex | f5372e950cb7ce5b3482c13ca576fa4b44dda155 |
| text_encoder.nex | d55bafe617f3d9e9bfbad19047a9a6fddc5a3624 |
| modern_flow_layout.nex | 6847e3a83cb53c94ebe43c2a7c92c63ece816096 |
| modern_flow_modulation.nex | 102bab9ba39b421bf212ff4857aa29bf92ea9dc7 |
| modern_flow_tiles.nex | 0fd0cd58d611e6f3b3987ca9158ccfd620967dbe |
| modern_flow_range.nex | a5b8a8027c027f7e013d5267d4aebf3415726895 |
| modern_flow_feature_major.nex | 8f671694d1f6bc0e48ca8cc154c8fdec88c8a11c |
| modern_flow_tiled_projection.nex | 961226cf3e1cb7c38abf2f89c7948ca06e8af66b |
| modern_flow_tiled_ff.nex | 8832bd08eed32d86bdb16a0c9ffaba135e0d861d |
| cpu_swiglu.nex | 4c3a9442ccfe61af980fe085482b727f349f55f0 |
| cpu_projection_pack.nex | 1a357cbd353ba162dc3cda56cfb9c6bf0f3b8059 |

The existing range test was run exactly:
tools/creator_swiglu_range_check.nex 9048b324375ad20f7075612db59c01413ef12219;
tests/cpu_swiglu_range_check.py f845f79d3efba673daece3e190c401c71f71ed4a;
tests/cpu_swiglu_check.py 5df4acd98db899d844c305d749fb9e64b10ed5f4.

    python3 -Bu tests/cpu_swiglu_range_check.py /absolute/nex

All three cases passed, including 55 output components per
separate/fused route on both run and interpret, plus 4,369 per
route on the adaptive 17-token/768-wide/257-hidden run case.
8,958 component comparisons against the independent oracle and
three bounds-refusal processes. Both fused and separate outputs
were identical, immutable fixture files verified. These are
synthetic BF16 safetensors files, not pretrained weights.

## New full feed-forward test

    python3 -Bu tests/cpu_ff_complete_check.py /absolute/nex --benchmark

Exact executed new Git blobs:
tools/creator_ff_complete_check.nex bde4bf3e49bf72cd04960545ff9b9617570c1f41;
tests/cpu_ff_complete_check.py 3d53086979aafe45175f2a7c8095b018974cb323.

Calls the actual production mft_ff_accumulate with nonzero input
and output column offsets, tail tiles, tail FF windows, initialized
residual destination, original OI and feature-major down projection.
Synthetic checkpoint payloads are written as genuine BF16
safetensors. Independent Python fsum dot products and SiLU verify
the complete residual output at the original tolerance 1e-10.
It also checks input activation and file immutability.

Actual run and interpret at shape (5,9,11,2,3,4), four routes
(scalar/CPU × OI/packed), passed 180 components each, max error 0.
Run at (17,768,257,16,32,64) with the adaptive route and three
alternating trials per output layout passed 78,336 components.
Across all 14 processes: 78,696 component checks, max oracle error
2.220446049250313e-16, maximum observed route delta 0.
Original OI wall seconds [0.820564820,0.785601885,0.748128274].
Packed wall seconds [0.742394208,0.766019310,0.845750879].
Median ratio 1.026x is marginal; the timing is not evidence of a
meaningful general speedup. It includes process startup, checkpoint
reading, complete FF and textual output. No performance claim
against Rust is made.

Both test harnesses are configured for the exact two-platform CI.
The local runtime predates the current candidate; the tested NEX
dependency closure matched the current sources. Current full CI,
Apple Silicon, full transformer image, pretrained generation and
video quality are still pending. No change to numerical operations,
backend defaults, main, historical goldens or tolerances.
