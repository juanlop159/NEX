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
