# Persistent neural DAG

The experimental reference supports up to 16 topologically ordered
nodes: one fixed HWC input, 3x3 convolution, ReLU, two-parent residual
addition, and global spatial GroupNorm. All nodes share one shape;
normalisation epsilon is fixed at 1e-5. Configuration and parameter
arrays are snapshotted on opening. Only descriptors returned by the
API may be used, and their nested arrays must remain immutable.
Graph topology, dimensions, parameters and total full convolution
work are checked before execution. The dense cached output payload
is capped at 4,194,304 scalars (32 MiB FP64); this excludes convolution
sessions, duplicated weights, intermediate tensors and VM overhead,
so it is not an RSS or total memory budget.

On update, the actual numeric change mask of every recomputed output
determines whether its consumers need evaluation. Convolutions use
pixel-support updates, pointwise operators still evaluate fully if a
parent changes, and GroupNorm is an explicit full-spatial barrier.
Residual addition checks both parents. If a changed input produces an
identical output (e.g. ReLU suppresses a negative perturbation), the
unchanged output is shared and downstream work is omitted, while
the updated convolution input snapshot remains valid. No-op input
retains the original state. New snapshots are returned only after
successful execution; old snapshots are not mutated.

The independent dense oracle verifies 680 output/metadata values over
eight transitions on a seven-node residual graph, including a ReLU
cancellation, global barrier, no-op and restored input. All internal
nodes must match a fresh dense NEX graph exactly; independent FP64
normalization uses existing tolerances. Six invalid requests are
refused. Actual convolution positions are counted; non-convolution
nodes report full spatial positions when evaluated. This is not a
general U-Net compiler, arbitrary shape graph, memory-bounded runtime
or trained video generator. No latency claim until measurement.

## Original-weight residual sequence control

nig_dense evaluates a validated descriptor without persistent sessions,
cache construction, or dirty scans. Both routes return complete HWC
outputs. The new benchmark uses the first 32 input/output channels
of two actual 128-channel CIFAR10 residual convolutions, and either
ReLU or spatial GroupNorm with eight groups and the corresponding
first 32 original norm parameters. This is a deliberately sliced and
rearranged residual subgraph, not the exact full pretrained block.
Five 16x16x32 inputs include a local edit, no-op, interior edit and
16 distributed changes. Three AB/BA sequence pairs after warmup must
match exactly inside NEX and pass independent PyTorch FP64 comparison
of 40,960 values per bridge. The dense route uses no session; the
persistent route counts initial cache construction and all graph
updates. The prevalidated descriptor and original weights are shared;
benchmark outputs are retained by both policies. Actual convolution
position counts and wall time are recorded, with aggregate RSS only.
The global bridge is a negative control for reuse, not a promise of
acceleration. No previous benchmark or numerical threshold changes.
