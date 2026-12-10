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
