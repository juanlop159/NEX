# Range-backed scalar GEMM

`nrw_matmul(path,name,x,m,k,n,tile_k)` multiplies a resident [m,k] matrix by
a named [k,n] weight tensor from a local immutable Safetensors checkpoint.
Weights can be finite F32/F16/BF16, widened to f64 per contiguous input-row
tile. It validates the full header against file size and requires exact
matrix shape. A single tile is capped at 1,048,576 elements; input/output
arrays and work retain the standard tensor limits. Tiles may be larger
than the remaining input dimension; the last tile is shortened.

For each output element the additions occur in ascending input-index order,
without a separate partial sum per tile. The output therefore follows the
existing scalar reference's arithmetic ordering. It reads one encoded tile
plus one widened tile at a time; the logical active weight payload is at
most (element_width + 8) * min(tile_k,k) * n bytes, excluding headers,
activations, VM scratch, GC retention, file cache and allocator overhead.
This is not a process RSS guarantee or native vectorized GEMM. Files are
opened through read_range; repeated size checks do not authenticate
same-size modifications. Do not use mutable/untrusted concurrent files.

The hermetic gate tests three dtypes, five tile sizes including a short tail,
225 exact dyadic outputs against both nt_matmul and an independent Python
Fraction oracle, and five input/shape/nonfinite refusals. Python constructs
the checkpoint and checks results; no Python is used by native inference.

Next steps are native typed buffers and SIMD microkernels, persistent
authenticated file handles, a bounded resident cache and prefetch policy,
followed by device transfer scheduling. The current kernel establishes
the correctness and memory-ownership contract before these optimizations.

## Ordered SIMD tile accumulation

The new tensor_tile(x,w,out,m,k,n,first,count) builtin updates an existing
separate output array with one contiguous input-row tile. The complete x
and out stay resident; only count*n weights are passed to the kernel. The
native VM uses f_axpy2 over independent columns and a scalar odd tail. No
allocation occurs inside the primitive. All dimensions, array lengths,
input bounds and output accumulator values are validated before mutation.
Output aliases of either input are refused; input aliasing is harmless.
The initial accumulator must have absolute values <= 1e210; the existing
1e100 input and 50-million-work caps bound normal complete GEMM sums.
The compatibility host uses the same ordered non-fused arithmetic.

nrw_matmul dispatches to this primitive when available; explicit
nrw_matmul_mode(...,1) retains the original scalar path. In either case
one tile continues the previous output sum rather than forming a separate
partial sum. The independent fixture now compares both paths against the
original dense reference and Fraction oracle across the existing 15
configurations. It also checks an adversarial 1e16 + (-1e16) + 1 across
tile boundaries, odd output widths and five additional refusals. No claim
of native speedup or process RSS bound until measured. This is not Metal.
