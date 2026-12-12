# TAESD real-weight decoder adapter (experimental)

The first external pretrained architecture targeted by IMAGE is the original
SD1/SD2 TAESD 1.3 decoder by Ollin Boer Bohan. This is a tiny distilled
autoencoder decoder, not a text-to-image model or denoiser. It reconstructs
RGB from a supplied latent. Do not conflate it with SDXL, FLUX, or newer
TAESD variants.

- Architecture and MIT software license: https://github.com/madebyollin/taesd
  (reviewed source commit fdbae2df989db95761f482efb8977e1182fb68d2).
- Published weight license: MIT, as declared on
  https://huggingface.co/madebyollin/taesd/blob/614f76814bbe30edbe2e627ace1c2234c81a2c0e/taesd_decoder.safetensors
- Pinned checkpoint revision: 614f76814bbe30edbe2e627ace1c2234c81a2c0e
- SHA256: f0fb51dd10d41c26612c070fa0b52ea0215a5ff90792134b4971109dd713c019
- Original author copyright (c) 2023 Ollin Boer Bohan. See
  THIRD_PARTY_TAESD_LICENSE.txt. Weights are not redistributed in NEX.

The adapter is an independent implementation using NEX tensor operations.
It validates the checkpoint index once, expects F32 tensors with exact
names/shapes, converts OIHW convolution weights to OHWI, uses the original
latent clamp, residual ReLU blocks and nearest-neighbor upsampling. Layers
are decoded as needed, not all widened to f64 simultaneously. This is still a
whole-file byte string; it is not mmap or streaming from SSD. Scalar compute
caps restrict the reference to at most four spatial latent cells. The QA
fixture uses one cell, with a fixed four-channel vector and an 8x8 output.

## Real-checkpoint correctness and measurement

From a clean checkout, build NEX, install PyTorch and safetensors in an isolated
Python environment for the independent oracle only, and run:

```sh
sh build.sh
python3 -m venv /tmp/nex-taesd-oracle
. /tmp/nex-taesd-oracle/bin/activate
python -m pip install torch safetensors
python tests/taesd_check.py --weights /tmp/taesd_decoder.safetensors --download \
  --nex bin/nex-linux-amd64 --repeats 3 --report /tmp/nex-taesd-report.json
```

On Apple Silicon use bin/nex-darwin-arm64. Repeat with --mode interpret and
a different report path if practical. The real-weight gate is optional and
separate from the hermetic default CI suite; a dedicated IMAGE pretrained decoder workflow runs on relevant branch changes, with Linux and Apple Silicon jobs and archived JSON reports. Default CI checks layout and
activation primitives on all three execution routes. The benchmark performs
fresh child-process measurements of NEX versus an independently assembled
PyTorch f64 decoder, with one reference thread. It compares all unclipped
values, max absolute error, RMSE and decoded PNG pixels. It records per-run
wall time, per-child peak RSS (Linux KiB converted to bytes; macOS bytes),
source SHA and binary hash. These are cold-process figures including model
load, runtime startup and output. They are not steady-state performance or
GPU measurements. A failed comparison must not be hidden or made to pass by
relaxing the threshold.

No correctness measurement is claimed until this script runs on the pinned
checkpoint. The download is explicit and hash-verified. No Python or PyTorch
dependency is introduced into NEX inference. The 8x8 fixture is a numeric
conformance test, not a visual-quality benchmark. A separate quality test
will require real encoded latents and a representative licensed dataset.

The convolution loader now decodes F32 OIHW values directly into the OHWI
working array instead of allocating both layouts. For a 64x64x3x3 layer
this eliminates one 36,864-element numeric array (294,912 bytes of logical
f64 payload); actual RSS savings depend on the VM and allocator. Real-weight
comparison remains required, with unchanged tolerances.

The specialized 3x3 HWC correlation reuses the at-most-nine valid input
offsets for every output channel of a pixel. It preserves the scalar
reference's exact reduction order. The hermetic fixture verifies direct
F32-to-OHWI decoding against the original transpose, compares both kernels
exactly on 20 image shapes (including 1x1 and degenerate edges), checks
450 dyadic results against a Python Fraction oracle, and refuses wrong
shape and dtype. These are correctness checks, not throughput measurements.

Direct weight decoding now also uses a 255-cell binary64 exponent lookup
and decodes four F32 bytes directly. It replaces repeated exponentiation
with an exact lookup and avoids the generic per-value little-endian loop.
The differential gate checks 2,040 bit patterns spanning every finite F32
exponent class, both signs and four fraction patterns (including smallest
subnormals, zero and maximum finite values), and refuses both infinities
and a NaN. Equality is exact against the generic decoder; signed zero is
not distinguished by the numerical API. This is a candidate optimization,
not an established speedup until the real-weight A/B gate completes.

## Paired performance gate

The first two Linux CI reports were obtained on different runner images:
63e2d3b5 used 15.436 s and 35,274,752 B RSS; c8c1859b used 23.428 s and
34,955,264 B RSS. Both passed the real-weight numerical comparison and
PNG equality, with max absolute error 7.77e-16. These are observations,
not evidence of a speed regression or improvement attributable to code.

`tests/taesd_ab.py` compares the current revision with the frozen baseline
63e2d3b51afdc2d30428c3264505d8ece92f7b75 in separate builds on the same runner.
It verifies the checkpoint and both revisions, warms the file cache with
one fresh process per engine, runs three paired measurements in alternating
order, checks each result against the unchanged f64 reference and exact PNG
oracle, and reports per-run RSS/time plus paired median speedup. It reports
rather than enforces a performance target. The workflow archives both reports
and uses per-SHA concurrency, so new commits do not cancel older Apple
Silicon measurements. Results must be attributed to their actual SHA.

## Direct range-backed model inference

`ta_decode_file(path,x,h,w)` executes exactly the same decoder graph as
`ta_decode(data,x,h,w)`, but holds only the validated header/index and reads
individual F32 tensor byte ranges on demand via the new VM builtins. It never
calls whole-file read on the model. The largest original 64x64x3x3 weight
payload is 147,456 bytes; this is a bound on one encoded weight buffer, not
on process RSS, VM scratch capacity, OS file cache or decoded activations.
File size is checked after each read. The checkpoint must remain immutable;
this is not cryptographic verification of each tensor or a persistent handle.

The existing exact-rational fixture also compares the on-demand weight layout
against the original full-buffer path. The dedicated real-weight workflow
runs both storage modes against the unchanged PyTorch FP64 and pixel oracle;
`tests/taesd_check.py --storage range` selects the new entrypoint. No memory
or speed improvement is asserted until measured on the same hardware.

## Exact halo tiling and larger latents

The experimental decoder accepts up to 64 input latent pixels (four
channels). For layers exceeding the existing 50-million scalar-product
kernel cap, ta_conv3_tiled extracts clipped 16x16 interiors with a
one-pixel halo, runs the same 3x3 kernel, and copies only interior results
back to their global coordinates. Only the true image boundary uses zero
padding for retained results; internal tile edges have all neighbours.
The original kernel's cap and reduction order are unchanged. The tiled
path also checks total layer work <= 200 million scalar products and
conservative halo-inclusive work <= 500 million. Input and output arrays
remain resident; this is not a whole-network activation streaming scheme.
The fixture checks 1,350 exact outputs across 60 shape/tile configurations
against scalar, accelerated and independent rational arithmetic, including
nonsquare edges and four invalid cases. The old 1x1 latent gate remains
unchanged; a new real-checkpoint test uses a deterministic 8x8x4 latent,
64x64 RGB output and compares every one of 12,288 channels against the
independent PyTorch FP64 reference and exact PNG oracle. Run:

    python tests/taesd_check.py --weights /tmp/taesd_decoder.safetensors \
      --nex bin/nex-darwin-arm64 --storage range --latent-size 8 --repeats 1

The larger test is a decoder correctness and process measurement, not a
visual-quality score or proof of text-to-image generation. No throughput
or memory claim for the tiled path until this test completes.

## Experimental 16x16 latent / 128x128 decode

The default decoder remains capped at 64 latent positions. The opt-in
range-backed ta_decode_file_extended accepts up to 256 positions.
The same network graph and original scaling convention apply. Larger
convolutions use bounded contiguous spatial row blocks or exact clipped
halo tiles, retaining the existing 1,048,576-element array limit and
50M MAC primitive cap. Explicit extended per-layer cap is 700M dense
MACs (1B conservative halo work). At 128x128 the largest 64-channel
activation is exactly 1,048,576 f64 elements; one 64-to-64 3x3 layer
has 603,979,776 dense MACs. These are analytical bounds, not measured RSS.

The synthetic oracle checks 969 exact outputs and four refusals, and
keeps prior default tests intact. Real-weight audit:

```sh
python3 tests/taesd_check.py --weights /tmp/taesd_decoder.safetensors \\
  --nex bin/nex-linux-amd64 --storage range --latent-size 16 \\
  --repeats 1 --report /tmp/taesd-128.json
```

Requires independent FP64 parity and exact RGB output (49,152 channels).
The developer has not executed the new route. No larger output or quality
claim. Existing original 8x8 evidence remains attached to its exact SHA.
