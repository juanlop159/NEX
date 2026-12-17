# Standard-runtime CPU attention acceleration

Backend 2 is an explicit experimental standard-runtime CPU route for
Klein. It uses tensor_gemm for matrix products and now also for the
joint attention score and weighted-value products. Qwen causal
attention still uses its existing bounded online reference; VAE
attention already routes its matrix products through mft_mm.
Neither GPU execution nor a new runtime dependency is introduced.

The NEX implementation prepares K transposed once per joint head,
then evaluates QK^T by bounded query panels. It normalizes each score
row in increasing key order with the existing stable softmax
semantics and evaluates PV with the same native matrix primitive.
The panel is limited by all three tensor dimensions and 50 million
logical score/value MACs. Each array retains the 1,048,576-element
limit. The extra transposed key buffer and query-score panel are
bounded but do increase scratch relative to the scalar per-row
reference. No dense all-head attention matrix is retained.
Missing tensor_gemm fails explicitly, with no silent fallback.

The staged supervisor now accepts backend 2 when rereading the run
identity; previously its receipt-chain validator admitted only 0/1
even though the launcher admitted 2. The host fixture now includes
the combined optimized route with backend 2, and rejects changing
backend during a resumed job. Full integrated launcher and native
image gates still require CI. Existing defaults and tolerance
contracts remain unchanged.

## Executed native evidence

The Linux NEX 0.0.18 runtime was recovered from the previously
audited artifact 16726717902 of run 49064867632. The extracted
runtime has SHA-256
63c9bb650cb809fa8c646cfb023d44993959f96bfb0a50319e7a2f82cba2b854.
The archive checksum and tensor.nex Git blob
fe15adee2f172736f680383b0a76b051b551263b were checked.

Executed native source identities (matched Git blobs):
- lib/cpu_attention.nex e7139afb23b7f32855b020c4aae3e9d14f94acff
- tools/creator_cpu_attention_check.nex 9a11aacc8e00729be8b5a16360fccb37b3fb92dc
- tests/cpu_attention_check.py 88c9e22ab5515b950950a57ae8364e7c57b8da3c
  (original matrix before optional representative benchmark flag)
- tools/creator_cpu_attention_limits.nex 7e0a6239652acb0fbc639dc0500f646becdcbc67

Both run and interpret passed 1,472 output component comparisons
each, covering rectangular attention, query panel sizes, single
key and high-logit fixtures. Max independent fsum reference error
1.1641521080463235e-12, maximum scalar/CPU difference 0 on this
runtime. Both routes passed the positive cap/transpose test and
refused five invalid configurations each. An initial test-only
bare return syntax error was corrected to return 0 before testing
and committing the exact limits source.

Alternating run timings (seconds, three per route), including process
startup, input construction and output:
- 24 queries, 128 keys, d=dv=32, panel 12:
  scalar [0.227582192,0.208548885,0.211010135];
  CPU [0.088185611,0.089169089,0.086123067]; median ratio 2.3928.
- 16 queries, 512 keys, d=dv=128, panel 8:
  scalar [1.745673805,1.747216507,1.635157516];
  CPU [0.368876432,0.347461565,0.352426454]; median ratio 4.9533.
  12,288 component comparisons over six processes, maximum absolute
  error 4.85722573273506e-17 against independent fsum softmax,
  maximum backend difference 0.

The second timing was executed using the same verified diagnostic and
Python test functions directly, then exposed as --representative.

    python3 -B tests/cpu_attention_check.py /absolute/nex
    python3 -B tests/cpu_attention_check.py /absolute/nex --route run --representative

These are synthetic CPU microbenchmarks, not full transformer or
original checkpoint latency. The new integration is in
lib/modern_flow_tiled_attention.nex. Standalone kernel tests executed
against the prior audited runtime; the full exact candidate build,
host receipt tests, complete synthetic image parity on backend 2,
Apple Silicon and licensed pretrained execution remain required.
No change to main and no claim of real learned image quality.
