# Spatial neural dependency propagation

A sparse edit is not automatically a sparse neural evaluation. A
same-shape local operator's dirty output is the set of tiles whose
receptive rectangles intersect a dirty input tile. ndp_expand uses
an integral image of the tile mask to evaluate rectangular dependency
queries in O(tile count) work. ndp_union handles multiple local
dependencies (e.g. pointwise skip mixtures). ndp_global conservatively
marks all output tiles when any input changes; global attention and
spatial GroupNorm must not be treated as local operators.

ndp_conv3 executes only marked output tiles for a same-shape,
zero-padded, stride-one HWC/OHWI 3x3 convolution. The full input is
still resident. Kernel and bias must be unchanged; the input dirty
mask must cover every changed value. Its accumulation order matches
the existing scalar reference (ky,kx,channel); it returns tile IDs,
tile tensors, propagated mask and evaluated spatial positions. The
caller must preserve clean outputs from a compatible old version.
No dense output is allocated, but all dirty outputs are retained.
The existing 50-million work bound applies to evaluated positions.
Changing weights, padding, shape, conditioning or other dependencies
requires suitable invalidation; arbitrary graph-wide correctness is
not claimed.

The fixture checks each single dirty tile and an empty mask at
three rectangular radii, global invalidation and union, then a
learned-operator-shaped synthetic convolution with two input edits.
An independent per-pixel dependency enumeration and rational
convolution oracle checks 862 outputs. Only 36 of 99 spatial
positions are evaluated in the selected case, with exact dense
parity and unchanged clean values. This is an operation-count
experiment, not a speed or quality benchmark; full model reuse
requires tracking global dependencies, learned conditioning and
precision. No pretrained model path is modified.

## Native-kernel dispatch and real-checkpoint pair

ndp_conv3_fast dispatches each dirty tile row to tensor_crows, retaining
the same bounded direct scalar fallback and ordered arithmetic. The
existing synthetic fixture checks exact scalar/fast parity on all
execution routes. The specialized hosted pair uses the original first
CIFAR10 residual convolution (first 64 output channels) with a deterministic
32x32x128 input and one local edit. Dense execution evaluates all 1,024
positions then crops the top-left 16x16 region; local execution evaluates
256 positions selected by conservative 8x8 tile propagation. Both print
the identical 16,384 output values. Independent PyTorch FP64 checks the
crop and confirms unchanged outputs outside the conservative region.
Three alternating pairs after warm-up measure both whole-process and
operator time with exact same-binary dense/local equality, the existing
numerical gate, RSS and checkpoint/binary/source hashes. The theoretical
75% fewer spatial positions does not imply 4x measured speed: repeated
input validation and dispatch can dominate. No runtime performance
or model-level quality claim until the new workflow completes.

## Batched position gather (response to independent QA)

At 88edfec the independent Linux paired test passed numerically but the
selective implementation was slower: median dense/selective operator
ratio 0.7271x, process ratio 0.8620x, despite 256 vs 1024 positions.
See PR #55 comment 7592900518. A plausible overhead source is repeated
validation and row dispatch (32 calls in that case). tensor_csel takes
one array of requested flattened spatial positions in caller order,
including repeats, with one finite/shape/position validation and one
result allocation. It preserves ky/kx/channel order and existing work
caps, and reacquires all four array roots after potential moving GC.
The selective fast wrapper now packs tile-major positions and calls it
once when available; mode 1 preserves the former rowwise kernel and
mode 0 preserves the scalar route. The wrapper still allocates a packed
output and individual tile arrays; this tradeoff must be measured.
Tests require exact parity of all three routes, a separate rational
90-value gather oracle (including out-of-order/repeated positions), six
refusals, and forced relocation of the position array. No speedup is
claimed until a new paired real-weight measurement.

## Density sweep

The additional workflow preserves the original 64-output-channel case
(256/1024 positions) and adds a controlled 32-channel sweep at 25%,
56.25% and 100% selected positions. All three policies (dense, historical
rowwise, batched gather) use the same binary, weights, input edit, and
ordered tile output within each fixture. The independent PyTorch reference
checks all selected values and verifies unchanged outputs outside the
conservative mask. Warm-ups precede three cyclic orders; operator and
fresh-process timings, RSS, hashes, and paired ratios are recorded. The
full-density case is a negative control; local computation can be slower
when the selected region is large. Operator duration includes mask,
dispatch and assembly; isolated phase instrumentation remains future work.
No crossover threshold or measured speedup is asserted in advance.

## Packed convolution plan and zero-copy tile addressing

At 32bebe43 independent QA (PR comment 7593460736) confirmed 75,776
exact outputs, zero error against FP64 and batched operator ratios
3.161/2.767/1.586/1.164x. Process ratios were mixed (0.767x at 56.25%).
The new optional packed_conv.nex API separates immutable position-plan
construction from execution. A single tile-major output is returned
with tile IDs and spatial offsets; consumers can index it directly
without splitting and rejoining individual arrays. Explicit dense
and gather policies produce identical layout. Empty masks allocate no
activation output; all inputs are still checked. Plan descriptors are
trusted immutable caller-owned values produced by ndk_plan. The gather
path uses existing native validation; older runtimes fall back to dense
under the original work bounds. No historical path is changed or
empirical crossover inferred. Independent rational fixture covers
clipped edge tiles, every single tile, empty and full masks, and five
refusals. Actual latency/peak RSS remain to be measured.

## Balanced in-process phase measurements

The new real-weight harness retains the four existing fixtures and all
historical benchmarks. Within each fresh process it loads the shared
input/weights once, warms all three policies, then executes all six
permutations of dense packed, legacy tile arrays, and gathered packed
output. Every trial must match the same dense result exactly before
its timing is accepted, and the independent FP64 oracle is unchanged.
Record setup, plan creation, API duration, additional assembly and total
separately. API duration is not pure arithmetic: validation, dispatch,
allocation and (legacy only) repeated planning/splitting remain inside.
The common plan creation is included in every timed policy for comparison;
the legacy public API also constructs its own plan. Aggregate RSS is
for the complete process, not a per-policy RSS comparison. The existing
fresh-process density sweep remains the startup-inclusive comparison.
No automatic dispatch threshold or speed claim before results.

## Persistent local convolution session

conv_session.nex is a single-layer reference state machine. It snapshots
weights, bias and source input on creation, owns a tile-major output
cache, and derives changed source pixels by exact numeric comparison
of all channels against its previous input snapshot. The caller no
longer supplies an input dirty mask. Local dependency expansion is
conservative, and updated tile arrays are computed before constructing
a replacement state. Unchanged output tiles are shared as immutable
references; prior states are not modified. A no-op performs zero
convolutions and retains the version. The caller must not mutate any
returned state descriptor or nested array. Changing weights requires
opening a new session. The full input is scanned and copied on changed
frames, and the cache retains a full output distributed over tiles;
old snapshots remain resident if callers retain them. Numeric equality
is used, not bitwise signed-zero identity. The 50-million product cap
applies to the initial full operation. The reported output position
count is the conservative selected area, not the number of actual
positions executed by explicit dense policy. Dense materialisation is
optional. No arbitrary graph, attention or temporal model equivalence
is claimed. The independent rational fixture checks 1,010 values and
metadata over five updates including no-ops, edits on corners and
multiple tiles, old-state preservation, and six invalid cases.

### QA compile correction

The position descriptor always has numeric-array type; empty selection
uses a one-element sentinel guarded by zero count. This corrects the
list-to-array assignment rejected by hosted type checking in reviewer
comments 7593852991 and 7593924288. The result activation remains empty
for zero selected positions. Re-run all dependent oracles; no tolerance
or golden changes.

## Original-weight persistent sequence gate

A five-frame sequence now compares the full dense convolution to the
persistent local session, using the original first residual convolution
weights (32 output channels). A corner edit, numeric no-op, interior
edit and distributed changes exercise sparse, empty and full coverage.
The session's selected positions are 1024,256,0,576,1024 versus five
dense evaluations of 1024. The initial cache construction and full HWC
materialisation are included in each session timing; both routes must
produce identical complete outputs in the same process. An independent
PyTorch FP64 reference checks all 163,840 values under the unchanged
numerical gate. Warm-ups and three alternating sequence pairs reuse
loaded weights, and report initialization/compute/materialisation time,
selected positions, aggregate RSS and hashes. The analytical reduction
in selected positions is 43.75%; no measured acceleration or physical
memory reduction is asserted until the workflow completes. This is one
convolution with immutable weights and no global operations, not an
end-to-end video model.
