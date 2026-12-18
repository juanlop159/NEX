# FLUX.2 window reuse and CPU decoding

An overlapping convolution window can visit one physical input pixel
many times. In the virtual 2x expansion several logical sites can also
map to a single input. The first visit reads the original tile in channel
order. Later visits copy that channel vector from an earlier span of the
private result with `tensor_blit`. The spans are disjoint. The source tile
can be a numeric array or a list. Nothing is retained between windows.

The dispatcher selects reuse for at least 16 input channels, more than
one output position, a 3x3 kernel or virtual expansion, and an available
five-argument blit. The scalar implementation remains the fallback.
Padding is clipped in logical coordinates before dividing by the scale.
One-based offsets reserve zero for unseen slots. From the first through
last physical rows in the clipped halo the map uses at most 3,072
numeric slots for decoder calls. This follows from at most 1,024
consecutive positions, two partial rows and two halo rows at width 512.
That bound only covers the new offset array. It excludes VM overhead,
the existing output, live layers and caches.

Scalar panels of one or two columns now process four depth terms per
loop, in their original order per lane. A scalar tail handles the last
zero to three terms. Panel shapes, checkpoint packing, cache admission,
validation boundaries and operation counts stay unchanged. Backend 2
explicitly selects the existing standard CPU GEMM in both diagnostics.
The [decoder guide](FLUX2_VAE.md) lists input requirements.

## What was executed

The base was PR #160 at `52489edec1e41bc556622eb12b35f47e3a7f34ac`.
The measured NEX sources are in `a7382ac10dd4bd623d700099d42a81ce236c8fbd`,
the timed drivers in `f9c6fb38e614719d5ccf886b664da19c58cd5994` and the
wider prepared-token check in `559ef347bf678dda6793ddaf9a6a27b88e9c67c8`.
The JSON records include hashes of the actual programs and inputs.

The Linux x86-64 host reported AMD EPYC 9V74. Measurements used one
pinned logical CPU per process, `GOMAXPROCS=1` and `NEX_NO_UPDATE=1`.
Other checks overlapped the first series. Contention varied on this
shared machine. Use ratios within each series. No CPU exclusivity or
peak memory measurement is implied.

The NEX 0.0.18 executable came from [conformance run 49900035431](https://github.com/juanlop159/NEX/actions/runs/49900035431),
artifact 17178864998 at `862f573cb548f7c2fcd94bde944e98552c582e03`.
The archive and executable were verified. The host source trees
`cmd/nex` and `core`, plus `go.mod` and `build.sh`, matched the research
base. This was a prebuilt host executing the candidate NEX sources.
A clean build of the proposed commit remains an independent CI gate.

- ZIP SHA-256 `6a9269922a7384327567873a259853fe1554e3a17749b18c1130ac33f9153fe0`
- Executable SHA-256 `50dcd35ffd28f089b3a876dba8c558263f7d142c2e81d0a64b70f883654e8c6e`

## Full decoder

The 32x16 synthetic BF16 fixture uses stages 16, 16, 16 and 4. It
exercises all three virtual expansions. Each route ran once to warm
up per layout, followed by all six permutations of the three routes.
The table gives median seconds for six fresh `exec` processes per
cell. Wall time includes startup, model and job reads, RGB stdout and
PNG writing. Compilation, fixture creation and external validation are
outside the timer. CPU gain divides the candidate scalar median by the
candidate CPU median. The base scalar column isolates the independent
effect of changing the NEX code under the same backend.

| Series | Token tile / pixel tile / panel | Base scalar | New scalar | New CPU | CPU gain |
|---|---|---:|---:|---:|---:|
| [1](evidence/flux2-window-decode-linux-1.json) | 1 / 7 / 3 | 3.087 | 2.948 | 0.866 | 3.40x |
| 1 | 2 / 31 / 2 | 3.275 | 2.713 | 0.796 | 3.41x |
| [2](evidence/flux2-window-decode-linux-2.json) | 1 / 7 / 3 | 1.599 | 1.488 | 0.427 | 3.48x |
| 2 | 2 / 31 / 2 | 1.529 | 1.304 | 0.365 | 3.57x |

All 72 timed decodes shared one PNG SHA-256
`e351eb54e88934f6342ee2e954e68905d1fd7877c9c288221774ee7e0f74c2f9`.
All 1,536 RGB components per image matched the independent raster.
Maximum pre-clamp absolute error was 4.441e-15. Every invocation
checked that the input job and synthetic checkpoint were unchanged.

## Isolated patch gathering

These ratios compare the forced scalar and reuse implementations
inside a warmed NEX program. Allocation and a sampled checksum are
included. Each shape has a full independent padded-grid comparison
outside the timer, then four alternating pairs. The 1x1 expansion
has little margin and the tiny high-channel case has few spatial
positions. Neither result predicts total generation speed.

| Physical H x W | Channels | Kernel | Scale | [Series 1](evidence/flux2-window-gather-linux-1.json) | [Series 2](evidence/flux2-window-gather-linux-2.json) |
|---|---:|---:|---:|---:|---:|
| 16 x 32 | 32 | 3 | 1 | 2.04x | 1.96x |
| 16 x 16 | 32 | 3 | 2 | 2.96x | 4.17x |
| 5 x 17 | 16 | 3 | 1 | 2.44x | 2.36x |
| 5 x 17 | 16 | 1 | 2 | 1.06x | 1.16x |
| 8 x 16 | 128 | 3 | 1 | 4.32x | 3.98x |
| 8 x 16 | 128 | 3 | 2 | 7.07x | 8.88x |
| 3 x 5 | 512 | 3 | 2 | 14.67x | 14.84x |

## Correctness and reproduction

The [Linux test outputs](evidence/flux2-window-gates-linux.json)
include the script hashes, options, core assignments and individual
gate results. The existing spatial, key-cache, memory plan, owned
residual, narrow matrix and invalid-operand suites all passed.

The full virtual expansion suite passed all 20 scalar invocations with
zero error, including the previously timed-out case 4. The two large
interpreter results arrived after approximately 127 and 117 seconds
respectively. The patch cache suite passed 12 invocations with zero
error. The existing 180-second per-process timeout stayed in place.
These intervals come from successive output lines in the harness.

Independent checks covered 352,847 gather values in 101 calls, 21
invalid calls and 300 narrow outputs in 40 additional calls. Synthetic
prepared-token tests pass through Qwen, two Klein steps and the VAE.
In the wider 48x16 test changing the first token changed 14 of 2,304
RGB components. Both scalar and CPU outputs matched the corresponding
independent pixels, including after retiling. This is a sensitivity
test. Semantic adherence requires trained weights and visual review.

Run in the proposed source tree. Set `NEX` to the absolute executable
path and `BASE` to a separate tree at the base commit. Use fresh report
paths. Omitting `--baseline-root` compares the two candidate backends.
Omitting `--out` from the decoder check runs a correctness smoke test.

```sh
export NEX_NO_UPDATE=1 GOMAXPROCS=1
python3 -Bu tests/flux2_vae_gather_check.py "$NEX"
python3 -Bu tests/flux2_vae_virtual_up_check.py "$NEX"
python3 -Bu tests/flux2_vae_patch_cache_check.py "$NEX"
python3 -Bu tests/flux2_vae_check.py "$NEX" --cpu-gemm
python3 -Bu tests/qwen_klein_vae_check.py "$NEX" --cpu-gemm
python3 -Bu tests/qwen_klein_vae_check.py "$NEX" --cpu-gemm --wide --route run
python3 -Bu tests/flux2_vae_gather_benchmark.py "$NEX" --out gather.json
python3 -Bu tests/flux2_vae_window_check.py "$NEX" --baseline-root "$BASE" --out decode.json
```

The paired timings used Linux `taskset -c 5` for the gather and
`taskset -c 6` for the decoder. Select available CPU IDs on another
host. Open checks include independent clean builds, Apple Silicon,
the optional Vision host, publisher-weight parity and visual quality.
These experiments give no Rust comparison or video throughput estimate.
