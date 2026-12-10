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
