# CPU causal attention for Qwen grouped heads

Backend 2 now uses standard-runtime tensor_gemm for Qwen causal
attention in addition to Klein joint attention, projections and VAE
matrix products. Backends 0 and 1 retain the original Qwen online
attention. This is an explicitly selected experimental route.

The new NEX kernel prepares a transposed key matrix and value array
for the valid right-padded prefix once per K/V group, including when
the original full-padding projection route is selected. All queries
are retained. Each bounded query panel evaluates QK^T, masks future
keys before the softmax maximum and denominator, explicitly zeroes
their weights, then evaluates PV. Panels after the causal boundary
reuse the full-context CPU attention kernel. No approximate attention,
additional quantization, token truncation or silent fallback is used.
It requires tensor_gemm. Each array is limited to 1,048,576 elements
and each panel to 50 million score/value MACs. Preparation and score
panels add bounded scratch relative to the per-row online reference.

The online scalar reference and rectangular GEMM differ in floating
point reduction and normalization order; exact bitwise equivalence
is not generally required. The existing context tolerance is unchanged.

## Executed native evidence

Linux executable NEX 0.0.18 from the earlier audited artifact
16726717902 (run 49064867632):
SHA-256 63c9bb650cb809fa8c646cfb023d44993959f96bfb0a50319e7a2f82cba2b854.
The test used exact Git blobs:
- lib/tensor.nex fe15adee2f172736f680383b0a76b051b551263b
- lib/cpu_attention.nex e7139afb23b7f32855b020c4aae3e9d14f94acff
- lib/online_attention.nex 9addf1b732a118329fafe96d373fb6d7407664af
- lib/cpu_causal_attention.nex 7e8a38dd6c87ac7df44a806bab9e757e2f86c7cc
- tools/creator_cpu_causal_check.nex 8d4271c4ebd5c4bc10bf649d09385617810d9b66
- tests/cpu_causal_attention_check.py 35e01ffc07df33d85f92d0e973178390aa8a119a

    python3 -B tests/cpu_causal_attention_check.py /absolute/nex --route run --benchmark
    python3 -B tests/cpu_causal_attention_check.py /absolute/nex --route interpret

Both routes passed 4,648 output component comparisons each, against
an independent fsum dense masked attention oracle. Maximum oracle
error 1.0708101072509635e-13; maximum difference between backends
4.440892098500626e-16. Changing padding K/V to one million did not
change any output. Changing the last valid key/value did not change
earlier queries, and did change the permitted suffix. Fixtures cover
one valid key, fully valid context, mixed padding, rectangular head
widths, 33 valid keys (crossing the scalar 32-key block boundary),
high logits and multiple panel sizes.

Alternating run timings in seconds, including process startup and
output, three per route:
- n=64, valid=32, d=dv=32, panel=16:
  scalar [0.204915469,0.179357838,0.196005281];
  CPU [0.134501143,0.148549164,0.125347914]; ratio 1.45728.
- n=64, valid=64, d=dv=32, panel=16:
  scalar [0.232606068,0.194142544,0.191086727];
  CPU [0.132278244,0.124801644,0.138490860]; ratio 1.46768.

These are small synthetic CPU microbenchmarks, not full Qwen,
image generation or pretrained quality/throughput results.

## Resource accounting and integration

For N queries and L valid keys the logical causal pair count is
L*(L+1)/2 + (N-L)*L. Rectangular GEMM evaluates N*L pairs.
The new work planner includes nominal masked MAC overhead
2*depth*heads*head_dim*(L*(L-1)/2) for backend 2. For Qwen3-4B
with 512 positions and 64 valid, overhead is 445,906,944 MACs;
with 512 valid it is 28,934,406,144. This is extra arithmetic, not
an increase in learned model size. The operator can select backend
0 when that tradeoff is undesirable. The admission limit includes
the selected backend's count, and an existing job's sealed backend
must match the plan.

    python3 -B tools/klein_staged.py work-plan --out /private/job --backend 2 --valid-prefix --projected-context
    python3 -B tests/klein_cpu_work_plan_check.py

The work planner test actually executed on Linux: 1,066 independent
causal work configurations, twelve original geometry/admission cases
and invalid backend refusal. Exact blobs tools/klein_work_plan.py
601f3292ea58ab6d290365bfbc1d4d5189fa5dd9 and
tests/klein_cpu_work_plan_check.py
16071f3e218e9f52c39578093f6156880aed0630 matched.

Qwen integration in lib/qwen3_context_attention.nex shares one
preparation across grouped query heads for both padding routes.
The Qwen context test now additionally compares backend 2 directly
with backend 0 at each tap. CI is configured for these gates and the
full staged image fixture. The standalone kernel and planner tests
were actually executed; the exact current candidate Qwen integration,
full image gates, Apple Silicon and original pretrained checkpoint
run are still pending. No main merge or quality claim.
