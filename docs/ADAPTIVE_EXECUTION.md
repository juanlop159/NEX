# Adaptive execution: research programme

Status: experimental, additive, unmerged. The goal is a language-native
execution model that adapts the cost of computation without silently
changing its meaning. This is a research programme, not a novelty or
frontier-performance claim.

## Evidence and limitations

On the independent Linux audit of candidate 0fa4bb3, original CIFAR
weight slices produced 81,920 exactly matching dense/persistent outputs
and maximum absolute FP64 reference errors of 1.954e-14 (ReLU) and
9.770e-15 (GroupNorm). Speed was mixed across repetitions: some high-density
frames regressed. These are sliced residual graphs, not a full network.
Physical Apple Silicon and full conformance are separate gates.

New implementation candidates add target-specific lifetime planning,
cache-free graph descriptor compilation, exact pointwise change
propagation, and explicitly configurable convolution crossovers.
Developer-side algorithm checks are not runtime results.

## Principles

1. Separate mathematical semantics from the execution policy. Policy may
   change time, allocations, transfer count or scheduling, not validated
   numerical outputs.
2. Model dependencies by their actual domains: element, spatial stencil,
   channel group, global reduction and external state. Do not assume that
   a small input edit implies a small global output edit.
3. Report resource metrics with units and scope. Logical slot payload,
   persistent payload, allocator peak, process RSS, SSD bytes and joules
   are distinct.
4. Preserve deterministic ordering where reductions depend on floating
   point arithmetic. Separate exact numeric equality from approximate
   equality and from bitwise equivalence.
5. Keep reference paths and independent oracles. Report negative results
   and avoid adapting defaults to a single favorable benchmark.

## Research ledger

| Direction | Hypothesis | Falsification / gate |
| --- | --- | --- |
| Demand-driven graph and lifetime-aware execution | A requested output often needs fewer live activations than retaining all nodes. | Random DAG reachability and last-use oracles; exact all-target output comparisons; separate allocator/peak RSS measurement with no prebuilt caches. |
| Numeric differential propagation | Pointwise cancellation can stop invalidation without changing semantics. | All intermediate outputs compared exactly to baseline; sparse, dense, no-op and cancellation workloads; measure mask overhead. |
| Calibrated crossover | Dense vs selected kernels have hardware- and shape-specific crossover regions. | Balanced paired trials and holdout sequences; compare per-frame and aggregate latencies; report regressions, no default selection from a single run. |
| Semantic normalization groups | A change confined to one independent normalization group need not recalculate other groups. | Preserve the original reduction order within each changed group; adversarial group changes and all-group saturation; compare exact results and measured net cost. |
| Lifetime + recomputation planner | Under a memory budget some cheap intermediates are better recomputed than retained. | Deterministic DAG schedule, independent exhaustive optimum on small graphs, exact outputs, measured peak including workspace, explicit time cost. |
| Hierarchical weight residency | Coordinated tile lifetimes and asynchronous reads reduce repeated SSD traffic on memory-constrained devices. | Cold/warm runs, pinned weight hashes, instrumented bytes read, latency and actual RSS on a physical M4. Capacity is not throughput. |
| Deterministic temporal transport | Certified dependency reuse across related frames can reduce work without conflating motion with semantic correctness. | Real-weight sequences with occlusion, scene cuts and random noise; full dense reference and explicit invalidation. Report quality separately for any approximate modes. |
| Native execution and hardware adaptation | A common semantic graph can choose native CPU or Metal kernels with reproducible outputs. | Native/hosted equivalence; measured transfer costs, device memory and wall time; no performance claims from emulation. |
| Generative media composition | Neural image generation plus exact vector geometry/physics/audio can produce controllable media rather than raster-only output. | Full model architecture, pinned licensed weights, independent numerical and quality evaluation, repeatable rendering. |

## Near-term validation protocol

- Keep historical goldens and numerical tolerances fixed.
- Run both hosted execution paths and the Go-free native VM on each candidate.
- Audit exact commit IDs, binary/checkpoint hashes, commands and artifacts.
- Use physical Apple Silicon before deciding platform defaults.
- For a crossover, calibrate on one sequence and evaluate on a held-out
  sequence and multiple shapes; report median paired ratios and variation.
- Only after measuring total peak memory, including kernel workspaces and
  allocator behavior, advertise an end-to-end RAM budget.

No claim of invention priority follows from this ledger. Related work
includes graph liveness analysis, incremental computation, operator
scheduling, memory planning and tensor offloading; comparisons to prior
art are necessary before a novelty claim.
