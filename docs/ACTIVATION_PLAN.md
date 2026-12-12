# Activation lifetime planning (R08)

The pure DAG planner is a reference for execution scheduling, not a new
allocator or GPU implementation. Every operator allocates one output
and scratch while all dependencies are live. Each result is released
after its last consumer unless explicitly pinned. No aliasing, parallel
workers, recomputation, I/O or persistent weights are included in the
logical byte model. The graph has at most 64 nodes, explicit dependency
matrix, integer byte sizes, and pinned flags.

For a completed subset S, the live byte total L(S) depends only on the
subset, because a completed output is live iff pinned or it still has
an unfinished consumer. For ready node i, the during-step total is
L(S)+output(i)+scratch(i). Therefore the minimum possible peak follows
P(S+i)=min(max(P(S),L(S)+output(i)+scratch(i))) over predecessor states.
The exact subset planner (<=12 nodes) records an optimum and reconstructs
a valid topological order. Its exponential state count is explicit;
no claim of polynomial exact optimisation. The greedy method supports
up to 64 nodes, prioritising smaller immediate peak, then smaller live
total and node ID. It is not guaranteed optimal.

np_plan returns order, peak, per-step before/during/after trace, whether
that particular plan fits a budget, and whether exact optimality was
established under the model. Cycles and invalid schedules are rejected.
A greedy budget miss is not a proof of infeasibility. There is no hidden
fallback that exceeds a memory limit. This is a planning API only:
the executor must enforce the actual contract before it is meaningful
to call it a memory-bounded runtime.

The independent oracle enumerates every topological permutation for
17 six-node graphs and derives lifetimes using last-consumer positions,
rather than reproducing the subset algorithm. The adversarial graph
has optimum 59 logical bytes vs greedy 72, i.e. 18.06% less peak.
These are toy model values, not measured U-Net RSS. Existing inference
and golden files are untouched. Eight negative cases cover cycle,
self-edge, invalid sizes, budget, pin, method and invalid order.

## Reference execution contract

tensor_graph.nex implements a deliberately small pure vector IR:
ramp, add, multiply and affine, one FP64 output per node, equal edge
shapes and zero declared scratch. nxg_execute validates the graph,
operator arities, sizes, explicit order and predicted peak before
any activation is allocated. It allocates new outputs, checks the
logical size of actual live slot arrays at each step, drops slot
references after last use unless pinned, and verifies every observed
before/during/after byte total against the plan. The returned slots
contain only pinned tensors, with released slots replaced by zero.
The allocator and GC may retain storage beyond these logical
lifetimes, so this is NOT an RSS cap or proof of physical memory
release. Parameters, metadata, VM stacks and allocation headers are
excluded. It is a small executable proof-of-concept, not yet the
U-Net compiler or a general tensor graph runtime.

The independent fixture enumerates all valid orders for seven nodes,
verifies the exact output of two retained branches, compares planned
and observed logical traces, checks parity with natural order, and
refuses a budget one byte below the exact optimum and five other
invalid requests. All historical inference code remains unchanged.

## Independent QA follow-up: executable reordering witness

The original graph has equal optimal and natural peaks (256 bytes),
as reviewer comment 7592688720 correctly noted. The original case
remains intact. A second isomorphic graph declares the independent
pinned branch first, forcing natural order to retain it through the
critical section. The independent exhaustive oracle checks all 42
legal schedules and establishes 256 vs 320 logical bytes. At exactly
256 the planned order executes with all 16 output values identical to
natural order at 320; natural order at 256 is refused by the existing
preflight before any activation allocation. This is 20% less logical
live payload, not measured RSS; the actual allocator remains outside
the proof. No historical golden or tolerance is changed.
