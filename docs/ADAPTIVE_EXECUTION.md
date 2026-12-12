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

## Bounded recomputation and normalization crossover

`lib/recompute_plan.nex` adds an exact small-graph reference planner.
For up to eight nodes, it searches the finite state space of live
activation sets with input pinned, positive integer evaluation costs,
and free abstract eviction. A node may be evaluated only while its
parents are resident and an output slot is free. Dijkstra returns an
optimal proxy-cost schedule or an infeasible result. The runtime
replays the schedule with assertions and uses the original dense kernels.
The budget counts simultaneous activation slots, not real RAM, search
workspace or GC retention. It is not an optimal general-purpose memory
scheduler, and actual execution time is not the proxy cost.

The eight-node regression graph requires recomputation at four slots:
minimum proxy cost 23, versus 20 with five or more slots. Three slots
are infeasible. The independent Python oracle relaxes edges over
explicit sets rather than using the planner's integer masks or Dijkstra.
The expected numbers are mathematical fixture properties, not measured
performance.

Kalel's Linux audit at ef932b8 measured group-scoped normalization
against the global path: 3.454x, 2.399x, 1.746x and 0.671x for 1, 2, 4
and 8 edited groups respectively, with 163,840 exact values. The
all-group path regressed and the earlier real-weight GroupNorm local
speedup did not reproduce. See the [independent audit](https://github.com/juanlop159/NEX/pull/55#issuecomment-7599256381).

`nig_update_norm_calibrated` accepts a separate per-node cutoff for
normalization. The discovery pass stops as soon as it reaches this
cutoff, then runs full normalization. Returned group telemetry counts
actual evaluated groups, not undiscovered dirty groups. The existing
grouped default continues to use the full group count. The opt-in
benchmark `tests/groupnorm_calibrated_bench.py --cutoff 4 --nex /path/nex
--report /tmp/norm-cal.json` compares fixed policies with exact parity
and an independent FP64 oracle. Sweep thresholds on idle runners and
use held-out shapes and edit patterns before changing any default.

## Certified scheduling to 16 nodes

`lib/recompute_astar.nex` extends the bounded exact planner to the
existing 16-node graph limit. The search uses an indexed binary heap
and an admissible, consistent lower bound: the sum of costs of missing
ancestors, stopping traversal at resident activations. An eviction
cannot decrease this bound; an eligible computation decreases it by
at most its own cost. A goal popped from the queue therefore has
minimum proxy cost under the pinned-input, equal-slot model.

The search can return solved, proven infeasible, or inconclusive at an
explicit expansion limit. An inconclusive result is not a failure of
the graph and must not be described as infeasible. The reported open
lower bound is a certificate only for the bounded model. It excludes
allocator, parameter, search and kernel-workspace memory. The state
space remains exponential; 16 nodes are not a full-model solution.

The hybrid planner first tries three deterministic one-pass schedules
(topological order, immediate releases, and releases plus distance to
target). A successful one-pass schedule is optimal under the model
because it evaluates every required non-input ancestor exactly once.
If none succeeds, it falls back to bounded A*. A failed heuristic is
not a proof. All successful schedules replay with dependency, capacity
and cost assertions, and the same dense numerical kernels.

Independent developer algorithm replicas compared A* and Dijkstra
on 982 seeded cases (728 solved), with 1,752 versus 1,885 expansions
in aggregate. For the extended 16-node fixture at four slots, both
found proxy cost 31; A* expanded 121 states versus Dijkstra's 211.
These numbers are algorithm-level checks in JavaScript, not measured
NEX performance. The native/hosted fixture and independent generated
48-case corpus are the execution gates.

Next research: compress search state to the active dependency frontier,
partition large graphs without losing cross-boundary constraints,
and incorporate variable tensor sizes and measured recomputation costs.
A true RAM/SSD policy needs distinct transfer actions, verified data
identity, bounded staging buffers, and calibrated read/write costs;
do not silently reinterpret the existing logical slot budget as RAM.

## Fixture corrections and independent retest

The first A* regression fixtures accidentally used parent 3 instead of
parent 2 for node 4. The independent audit reproduced the actual graph's
21/18 proxy costs rather than the intended 23/20. Commit 44950d4 explicitly
aligns the topology with the independent oracle and requires a successful
fallback search. The corrected Linux positive fixtures passed with proxy
cost 31, 121 expansions and peak four logical slots; the independent
five-slot optimum is 28. The generated corpus passed in hosted and
ARM64/QEMU at ec8e8bb but only witnessed the one-pass path; the corrected
branching fixture is the separate positive fallback gate. The full hosted
wrapper then exposed a Python variable collision between modes; the cost
variable is now separate from the 680-value tensor oracle. Full rerun is
still required. See [audit](https://github.com/juanlop159/NEX/pull/55#issuecomment-7601495453).

## Creator-facing research priorities

The camera plane reference isolates deterministic geometric motion
from learned content. The next gate is to compose true 3D visibility
and temporal transport with a learned residual only in newly exposed
regions, with explicit hole masks, reference identity and separate
quality metrics. The current camera shot does not fill unseen geometry.

The seeded streaming sampler provides a controlled longer-trajectory
experiment with the same original checkpoint, explicit noise stream
and two spacing modes. Benchmark actual latency and RSS, record all
seeds and samples (including failures), then investigate model-specific
solvers and trained conditional models. Increased step count alone
does not imply improved quality. The existing 32x32 unconditional
model is not a candidate for production photoreal media.

## Depth-aware sparse repair interface

The current research candidate separates depth projection, coverage,
optional known-target-depth compatibility, tile/halo planning, and
explicit repair payloads. Reprojection always uses the original anchor
in the creator adapter, avoiding recursive resampling drift. This
does not solve motion estimation, depth estimation, occlusion completion
or long-horizon identity. Future learned repair must measure both
coverage and semantic errors, respect global operator dependencies,
and compare against independent full-frame inference on held-out scenes.
The full-recompute path is the reference, not a performance guarantee.
