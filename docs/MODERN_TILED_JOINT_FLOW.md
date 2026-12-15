# Tiled modern joint-flow execution (reference candidate)

Builds on #128's audited small reference. That audit passed run and
interpret, BF16 row-window projections and the 24-head RoPE fixture.
The old reference cannot allocate the full fused activation for the
illustrative 1,280-token Klein-sized geometry: 35,389,440 elements.

This opt-in branch implements the corresponding bounded execution
strategy for an explicit **synthetic** OI checkpoint layout. It is not
a complete or production-compatible FLUX.2 model.

## State and execution

Each token tile is a contiguous array of rows, with an independently
validated ragged tail. Maximum 1,048,576 elements per array, 128 tiles
and 12,582,912 elements for one logical state. These limits are
checked separately; the state never has to become one giant array.

Input projection loops over output-row weight panels first, reading
each panel once and applying it to all token tiles. In the optional
host path the original packed BF16/F16/F32 panel is reused for all
token tiles through vision_affine; the scalar path transposes only the
current decoded panel. Both validate the full OI descriptor first.

A single attention head's Q, K and V are generated at a time, Q/K
normalized per head and rotated. All text and image keys remain
visible to each query; query tiling is NOT a local-attention mask.
Scalar query windows respect the 50M-work cap; the host path calls
the optional rectangular attention primitive for each query window.
No full multihead score matrix or all-head QKV tensor is required.

The output projection is accumulated from successive attention-head
and SwiGLU feature windows. The accumulation order is head then
ascending MLP window; grouped sums are allowed to differ at rounding
level from the original dense reduction. No tolerance of existing
tests is modified. Output projection reads selected columns in each
OI row (one range read per output row per feature group); this
minimizes requested bytes but may have high file-open/syscall cost
at large geometry. No throughput or I/O speedup has been measured.
A future feature-major packed checkpoint layout could reduce this
cost; it would require its own exact conversion/hash validation.

The double-stream block uses separate image/text projections and
normalization but attends jointly with text first. Attention output
is split back at the original modality boundary. Independent MLP
updates follow. The stack joins and extracts token intervals across
ragged tile boundaries by row copies, never full-state flattening.
One immutable checkpoint per block and a separate readout checkpoint
are used. Weights remain frozen; no training or autodiff added here.

## Example shape accounting

    nex run tools/creator_modern_tiled_account.nex 1280 24 128 9216 128 341 256

Fields: tokens, hidden, fused width, token tile count, dense fused
elements, one state tile elements, one full-head elements, one FF
tile elements, bounded input weight-panel elements, MACs for one
single block, logical input/normalized/accumulator state elements,
one logical FF feature group.

At 1,280 tokens, hidden 3,072, FF 9,216, 128 token rows per tile,
256 FF feature columns:
- Dense fused activation: 35,389,440 elements (270 MiB of FP64).
- One state tile: 393,216 elements (3 MiB).
- One full head: 163,840 elements (1.25 MiB).
- One FF tile: 32,768 elements (0.25 MiB).
- Input weight panel: at most 390,144 elements at these settings.
- Three logical states: 11,796,480 elements (90 MiB).
- One block: 167,101,071,360 multiply-accumulates (shape estimate).

This shows a 90x reduction in the individual state tile size relative
to the dense fused activation, NOT a 90x reduction in peak process
memory. The outer lists, temporary activations, multiple heads'
intermediates during expression evaluation, allocator overhead, GC,
host work buffers, model bytes and file cache are not included.
Full-scale execution has not been attempted.

## Checkpoint and tests

Single-block fixture names: linear1.weight [3d+2h,d],
linear2.weight [d,d+h], q_norm.weight and k_norm.weight [hd].
Double-block names for each image/text prefix: qkv.weight [3d,d],
proj.weight [d,d], q_norm.weight and k_norm.weight [hd],
mlp_in.weight [2h,d], mlp_out.weight [d,h].
Stack uses double-I.safetensors, single-I.safetensors, and
readout.safetensors with readout.weight [output,d]. No arbitrary
external paths accepted by the diagnostic tool. These names are
NEX fixture conventions, not a validated publisher shard mapping.

    python3 -B tests/modern_flow_tiled_account_check.py /absolute/nex
    python3 -B tests/modern_flow_tiled_single_check.py /absolute/nex
    python3 -B tests/modern_flow_tiled_double_check.py /absolute/nex
    python3 -B tests/modern_flow_tiled_stack_check.py /absolute/nex

The three block/stack tests also accept --vision with the optional
host and --route run or interpret. They use real small BF16 file
fixtures with exactly representable weights, independent dense
scalar oracles, multiple ragged partitions, zero-gate identity,
cross-modal sensitivity, malformed input/nonfinite selected range
refusal and immutable checkpoint checks. Standard 180s per
subprocess. No claim that the full model fits or is fast.

Actual isolated NumPy FP64 arithmetic run in developer container:
7-token single block (tile/FF 1/5, 3/4, 7/13): max absolute
differences 5.551115123125783e-17, 1.3877787807814457e-17,
2.7755575615628914e-17. Unequal 5-image/3-text dual block
(2/4, 6/11): 5.551115123125783e-17, 3.469446951953614e-18.
This verifies the partitioned equations, not the NEX runtime or
the specific BF16 fixture programs. Exact checkout build and NEX
run/interpret/optional host, full-size checkpoint mapping,
model-specific IDs/scheduler, codec, text encoder, actual quality,
M4 and full CI are pending. No new pretrained weights, no default,
main, golden, tolerance or release changes.
