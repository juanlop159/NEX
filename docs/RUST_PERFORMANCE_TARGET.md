# Performance target: NEX against optimized Rust

The owner's goal is to build a genuinely competitive general-purpose
language and creative engine, including lower latency and resource
use than Rust implementations of selected media workloads. This is
a research target, not a claim of present superiority.

Start with one independent, reproducible CPU GEMM baseline:

    python3 -Bu tests/nex_rust_gemm_benchmark.py /absolute/nex --out /new/report.json

The Rust baseline uses rustc -C opt-level=3 -C target-cpu=native and
a cache-friendly i-k-j traversal, not a deliberately slow interpreter.
The exact same inputs, shapes and binary64 values are used on NEX
backend 2. Both exact dyadic and nondyadic inputs must match an
independent fsum oracle at the existing tolerance before timings
are accepted; every timed output is checked. Alternating trials
report all timings and medians; GOMAXPROCS=1 and single-thread
Rust establish an initial CPU policy, not full thread-affinity
control. Process wall time includes startup, allocation, preparation
and textual output. The result identifies runtime, source hashes,
platform, Rust toolchain and flags. It is not an isolated kernel,
optimized BLAS library comparison or image quality benchmark.
Rust and Python are development/measurement tools only; they are
not NEX application dependencies.

The isolated workflow runs on Linux x86-64 and Apple Silicon and
preserves the report regardless of which language wins a completed
comparison. Do not use a missing comparison to infer a speedup.
Next gates: optimized competing tensor libraries on matched CPU/GPU,
steady-state throughput and peak RSS/VRAM, then identical licensed
checkpoint prompt/seed/sampler/resolution comparisons, followed by
video motion, occlusion, temporal fidelity, export and latency.
No headline claim from one synthetic kernel. Preserve full outputs
and publish losses as well as wins.

The author executor has no rustc in PATH, so no Rust timing or
comparative result is claimed here. Use --nex-only only for a
local diagnostic; it explicitly emits null cross-language ratios.

## Amortized repeated-operation comparison

    python3 -Bu tests/nex_rust_gemm_batch_benchmark.py /absolute/nex --out /new/batch.json

This second baseline constructs identical inputs once per process and
compares one GEMM versus eight repeated GEMMs with one output
serialization. Each operation has an observable sampled contribution
to a checksum. Rust uses buffered output and black_box to prevent
elision; both paths validate finite outputs. The report includes
per-process medians, amortized wall seconds per GEMM, all individual
timings, logical MAC counts, full matrix and checksum oracle errors.
It does not subtract startup to invent a kernel-only measurement.
The original single-call comparison remains separately available.
CI retains both reports on Linux and Apple Silicon.

Actual author-side Linux diagnostic, exact Git blobs:
- tools/creator_cpu_gemm_batch.nex 8ee8a2bc8e974368adc0b1b808531497cf6fd639
- tests/rust/gemm_batch.rs b24820c310488954de146e19c57bff7d3831f620
- tests/nex_rust_gemm_batch_benchmark.py f4c1d93ee174094845f50069b53aaff6fc57a734
- lib/tensor.nex fe15adee2f172736f680383b0a76b051b551263b

Prior audited NEX 0.0.18 Linux binary SHA-256
63c9bb650cb809fa8c646cfb023d44993959f96bfb0a50319e7a2f82cba2b854.

    python3 -Bu tests/nex_rust_gemm_batch_benchmark.py /absolute/nex --nex-only --quick --out /new/diagnostic.json

All eight configurations passed (two geometries, dyadic/non-dyadic,
one/eight repetitions), including 32 processes (one warm-up plus
three timed trials per case), 147,456 full matrix component checks
and sampled checksums. Max matrix error 2.1316282072803006e-14,
max checksum error 1.0658141036401503e-14; all dyadic errors zero.
For dyadic 32x768x128, median single-process 0.115504848 s,
eight operations 0.166631611 s total or 0.020828951 s amortized per
operation. This illustrates startup amortization, not a new GEMM
kernel speedup. Rust was unavailable in the author environment;
all cross-language ratios are null. The Rust source is checked for
Git identity but not compiled or timed locally. Exact-build CI and
comparison against strong optimized Rust libraries remain pending.
