# Qwen integrated CPU context validation

Candidate source 5bdcff2299ae983b86efb7bcb88d0375ed706a7c,
plus test-only case selector 9d4dd312353c761bd3fd4b19ff4b9d6d158760c2.
The Linux runtime is the previously audited NEX 0.0.18 executable
from artifact 16726717902, SHA-256
63c9bb650cb809fa8c646cfb023d44993959f96bfb0a50319e7a2f82cba2b854.
No new runtime build or original publisher weights are claimed.

## Executed native integration

The actual Qwen encoder, grouped attention, BF16 shard lookup,
projection and feed-forward sources were reconstructed with exact
Git blob identities. Independent fixture/oracle and entry blobs:

- lib/qwen3_context_encoder.nex 8037110e8a38bde7ed5a59eab7bd118bf82865f0
- lib/qwen3_context_attention.nex 055bc9913165ef3297384ecc2c1a072626853757
- lib/qwen3_context_weights.nex 903a19c41d19ec1eddbdd51212be51297ba1081a
- tools/creator_qwen_context.nex c2750f1d131f07531706c2020806b3a3dfbb6863
- tests/qwen_context_check.py 8f7ba1f5fc7b878e56b07397f1bc398169519b65
- tests/qwen_context_oracle.py a2c9ddef92e8c837753bf3bd623ed2ff3c4f33f6
- tests/qwen_valid_prefix_check.py b9ad567e6d2d8362ebf24d9fd905c4306c3ef0d0

The earlier CPU attention, causal panel and projection libraries
retain their previously recorded blob identities. Local dependency
hashes were collected; a redundant fresh bulk GitHub lookup hit
the tool-call limit. The source entry and newly reconstructed
Qwen and test blobs matched individually.

The fixture uses geometry [17,6,4,2,4,9,4], three tapped layers,
five token positions, two genuine synthetic BF16 safetensors
shards. This is a complete execution of that fixture encoder,
not a 4B-weight run. The full run matrix initially hit the
executor time limit after 29 of 30 backend/case pairs; that
interrupted run is not counted as a pass.

Added repeatable --case VALID TILE to the existing test, with
duplicate/invalid combinations rejected and --quick mutually
exclusive. The default CI matrix is unchanged. Three disjoint
blocks covering all fifteen cases completed:

    python3 -Bu tests/qwen_valid_prefix_check.py /absolute/nex --route run --cpu-gemm --case 1 1 --case 1 2 --case 1 5 --case 2 1 --case 2 2
    python3 -Bu tests/qwen_valid_prefix_check.py /absolute/nex --route run --cpu-gemm --case 2 5 --case 3 1 --case 3 2 --case 3 5 --case 4 1
    python3 -Bu tests/qwen_valid_prefix_check.py /absolute/nex --route run --cpu-gemm --case 4 2 --case 4 5 --case 5 1 --case 5 2 --case 5 5

60 native processes, 5,400 scalar comparisons against the
independent dense fsum oracle; maximum error 2.220446049250313e-16;
maximum CPU-to-scalar difference 1.1102230246251565e-16.
Both full and valid-prefix paths, all padded query outputs,
and source file immutability passed.

Representative interpret cases (each separately with --route
interpret --cpu-gemm --case): (1,5), (3,2), (5,1) passed 12
processes, 1,080 comparisons; maximum oracle error
1.3270634591222574e-16; CPU-to-scalar delta 1.1102230246251565e-16.
The full fifteen-case interpret matrix remains pending.

## Production-sized grouped attention dispatch

Exact entry tools/creator_qwen_group_panel_check.nex
b1d385372986416d1d3d7ac41801f4146134873a.

    nex run tools/creator_qwen_group_panel_check.nex 255
    nex run tools/creator_qwen_group_panel_check.nex 256
    nex run tools/creator_qwen_group_panel_check.nex 512

All three passed with 512 queries, width 128, four query heads,
tile 32. The cached policy is disabled at 255 and enabled at
256/512, cache budget checked. 786,432 component comparisons
against the existing native rectangular path at tolerance 1e-10.
This is a production-sized attention dispatcher test, not a
full 4B encoder run or independent dense oracle at that geometry.

No timing superiority against Rust, no pretrained generation
claim. Exact full Linux/Apple Silicon build and CI, complete
Klein/decoder accelerated image fixture, publisher-weight image
and video evidence remain open. No tolerance, default or main
change. Avoid resetting validated source candidates with
unrelated changes while waiting for CI.
