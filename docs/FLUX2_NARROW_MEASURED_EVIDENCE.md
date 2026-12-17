# Narrow scalar GEMM — measured historical-host evidence

Candidate source: PR #158, 48bdc17ceabd430965fe99fcf3729c7455344834. The author recovered Linux artifact 16831648381 from the successful conformance run 49181788659 and verified the archive checksum (SHA256 2280c2980641537f376a1dad30cb5aca30b8ac9eb983085c03c33472de5962ac). NEX 0.0.18 executable SHA256 42b1d47e27ff0172f9c5ea5036e824e14780cf17c4666781d9f5c8ce82c5bfbe. Linux x86_64 Xeon Platinum 8573C, five visible CPUs, GOMAXPROCS=1, no CPU affinity guarantee. Historical binary plus exact source overlay, not exact-head compiler build.

Verified Git blobs: tensor fe15adee2f172736f680383b0a76b051b551263b; narrow ecc29c3355b1b579796af24f8d5768adb063590e; check 24ae74d696d9b9a3ac1a648a2556fb9dda7fc1a1; benchmark 8bea3e40989557b0480e751dafdb50cb0ba9042b. The compiler check passed. Local independent harness completed 48 source run/interpret invocations and 440 numeric outputs, covering three small geometries, all panel widths and dyadic/non-dyadic inputs. The full suite was interrupted by the outer container timeout. Cached exec separately passed four non-dyadic 32x288 cases (320 outputs) and refused three invalid inputs. The full FLUX.2 decoder, large convolution diagnostic timeouts, and exact-head suite are NOT cleared.

Internal A/B measurements of eight warmed scalar GEMM calls, three alternating pairs, non-dyadic fixtures, complete output and sampled checksum checked against independent host sum. NEX performs exact equality to nt_matmul before and after timing. Compilation, fixture preparation and final serialization excluded; validation and allocations included. No Rust comparison.

| Output width | Reference seconds (median) | Narrow seconds (median) | Reference/narrow |
|---|---:|---:|---:|
| 1 | 0.125067439 | 0.067588048 | 1.850x |
| 2 | 0.178771724 | 0.090195379 | 1.982x |
| 3 | 0.228381946 | 0.113406356 | 2.014x |
| 4 | 0.294471756 | 0.127499418 | 2.310x |

Raw paired sample arrays, reference / narrow (seconds):
- n1 [0.135329409,0.11263377,0.125067439] / [0.060536179999999995,0.06758804799999998,0.090606245]
- n2 [0.181088955,0.167952352,0.17877172400000002] / [0.09019537899999999,0.093782809,0.08869956199999998]
- n3 [0.22838194599999997,0.245544202,0.22712386] / [0.113406356,0.130351557,0.112682745]
- n4 [0.294471756,0.305154608,0.28461663800000003] / [0.127499418,0.12327246700000001,0.13800482800000002]

Maximum absolute error versus host 4.884981308350689e-15. Historical bytecode SHA256 d973935897372d5f9a270695c067032b36ab470f3d1729567c01ff9b24b4e3ab; raw historical JSON SHA256 37d24737d842df13517dd3c1715b4e58a23187ed9df5273a78625bcb2f64b77b. The newly packaged standalone Python harness reproduces the same protocol but has not itself been executed in this turn. No change to candidate #158, production tolerances or main. Re-run on exact current build and Apple Silicon before any integration decision.

    python3 -Bu tests/flux2_vae_narrow_benchmark.py /absolute/nex --out /new/narrow.json

Independent audit: https://github.com/juanlop159/NEX/pull/158#issuecomment-7824342256
