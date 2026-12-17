# CPU SwiGLU shared activation windows

The feed-forward input path computes gate = X Wg^T and up = X Wu^T,
then SiLU(gate) * up. The new NEX implementation prepares X^T once
per token tile for the entire feed-forward block. It evaluates both
original output-major weight panels as Wg X^T and Wu X^T, applies the
same stable SiLU and product in output-major order, then scatters the
combined result once. It does not combine or reorder the downstream
output-projection accumulation groups.

The optional backend-2 policy selects input width >=768, token tile
<=64, FF window >=64, hidden width >=4 windows and >=2 token count,
and at most 4,194,304 additional cached binary64 activation elements
(32 MiB payload, excluding runtime overhead). The original per-array
and 50-million-MAC product limits remain. Other backends or shapes
retain the existing path. This is a bounded heuristic, not a claim
of speed on every CPU. The mathematical workload and weight read
spans are unchanged; holding two weight panels at once changes
temporary residency. No new checkpoint, precision or model is used.

Qwen can use gate and up descriptors from separate shards; Klein can
use disjoint offsets within a fused weight tensor. Both share the
same NEX kernel and bounded preparation, with no external model
inference service. Existing output projection accumulation and
feature-major sidecar behavior are unchanged.

## Executed Linux evidence

Runtime: previously audited NEX 0.0.18, artifact 16726717902,
binary SHA-256 63c9bb650cb809fa8c646cfb023d44993959f96bfb0a50319e7a2f82cba2b854.
Exact executed and subsequently verified Git blobs:
- lib/cpu_swiglu.nex 4c3a9442ccfe61af980fe085482b727f349f55f0
- tools/creator_cpu_swiglu_check.nex 2ac5fa75091b15070b042edf7c41112bd394d1b8
- tests/cpu_swiglu_check.py 5df4acd98db899d844c305d749fb9e64b10ed5f4

    python3 -Bu tests/cpu_swiglu_check.py /absolute/nex --route run --benchmark
    python3 -Bu tests/cpu_swiglu_check.py /absolute/nex --route interpret

Both routes passed 906 independent fsum/SwiGLU component comparisons
each, including non-dyadic inputs, panel tails and policy-disabled
geometries. Maximum oracle absolute error 7.105427357601002e-15;
observed difference between implementations zero. The positive
automatic-policy fixture (17,768,257,16,64,32) also matched all
4,369 components exactly between the two implementations.

Alternating three-trial native run medians (seconds):

| Tokens / width / outputs / tile / FF window / panel | Previous | Shared | Ratio |
| --- | ---: | ---: | ---: |
| 33 / 768 / 512 / 32 / 128 / 64 | 1.379857 | 0.716230 | 1.927 |
| 32 / 2560 / 256 / 32 / 64 / 32 | 2.179611 | 1.047214 | 2.081 |
| 32 / 3072 / 256 / 32 / 64 / 32 | 2.519702 | 1.215906 | 2.072 |

All six outputs for each geometry were identical. Timings include
process startup, synthetic matrix construction and textual output.
They do not measure disk-backed inference, full FF down projection,
real model latency, peak RSS or performance against Rust.

## Integration gates

    python3 -Bu tests/cpu_swiglu_range_check.py /absolute/nex

The added production-range test covers actual BF16 safetensors,
separate shards, fused nonzero offsets, tail windows, immutable
weights, independent numeric oracle and invalid span refusal.
It is configured in both platform CI jobs, but not yet executed
in the author environment. Exact current build and complete
pretrained Qwen/Klein/VAE image pipeline remain pending. Do not
promote this experimental backend before the applicable gates pass.
No goldens, tolerances or stable backend defaults were changed.
