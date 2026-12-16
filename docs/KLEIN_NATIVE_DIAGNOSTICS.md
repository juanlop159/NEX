# Independent Linux runtime diagnostics for staged research

The author environment previously lacked a NEX executable and could
not clone the repository. A prior successful NEX conformance build
was retrieved through GitHub Actions artifact 16726717902, run
49064867632, the verified Stage 2B baseline. Its bundled tar.gz
SHA-256 check passed. The executable reported NEX 0.0.18 / NEXBC1,
Linux amd64; executable SHA-256:

    63c9bb650cb809fa8c646cfb023d44993959f96bfb0a50319e7a2f82cba2b854

No installation or update was performed. The current branch's test
entrypoints and transitive NEX imports were reconstructed from
GitHub and their Git blob IDs checked. The artifact's prior executable
is NOT an exact candidate-SHA build; these are focused compatibility
and kernel diagnostics, not release conformance.

## Results from actual NEX execution

    python3 -B tests/klein_stage_native_transport_check.py /absolute/nex --route run
    python3 -B tests/klein_native_packed_projection_check.py /absolute/nex

The transport run passed 11,664 numeric component comparisons over
all three tensor kinds (raw context, latent, projected context),
three tile sizes, both binary64 readers and exponent-stratified inputs.
Nonzero decoded values matched their exact binary64 bits; numerical
zeros were compared without requiring the sign of zero. Wrong kind,
truncation, nonfinite and out-of-range inputs were refused.
For a synthetic 8192-value projected context, alternating timings
(in seconds including startup, compilation and file I/O) were:

    reference: 0.31607967, 0.29775039, 0.28889251
    span:      0.27120743, 0.28623096, 0.26951120

Median reference/span ratio: 1.09787. This is a small transport
benchmark, not a whole-model inference speedup.

The complete interpret transport suite exceeded the author-side
20-second command limit; no complete result is claimed. A reduced
interpret smoke check independently passed 96 component comparisons
(16 values x 3 kinds x 2 readers), including subnormals and extremes.

The packed projection diagnostic passed both run and interpret:
420 exact scalar component comparisons (35 output values x 3
tile/panel pairs x 2 layouts x 2 routes). The independent Python
oracle uses dyadic inputs and independently written BF16 safetensors.
Both layouts returned identical stdout; the checkpoint bytes stayed
unchanged. This validates the scalar output-projection kernel, not
the complete composed model or production sidecar audit.

The new tests are in the staged research CI workflow. Full native
candidate build, projected/packed complete latent/PNG parity,
Apple Silicon, original model weights, and visual quality remain
pending. The old runtime result cannot promote the draft or
justify a main merge.

## Source identities

    lib/weights.nex 5b6382179b775ee2b26c79cf2c294a530d32ff12
    lib/tensor.nex fe15adee2f172736f680383b0a76b051b551263b
    lib/transformer.nex 1dfdf7ad1bcb828d99d203e2a4c174eced4d85c5
    lib/modern_flow_layout.nex 6847e3a83cb53c94ebe43c2a7c92c63ece816096
    lib/modern_flow_modulation.nex 102bab9ba39b421bf212ff4857aa29bf92ea9dc7
    lib/modern_flow_tiles.nex 0fd0cd58d611e6f3b3987ca9158ccfd620967dbe
    lib/klein_stage_io.nex 16a0238feb282f59385815af784098738033ae19
    tools/creator_klein_stage_span_io.nex ff7efdac7620d537826ac4051d07b6a1ce853173
    tests/klein_stage_native_transport_check.py b54ea135499c5001b0c660c3571df26a553ba436
    lib/text_encoder.nex d55bafe617f3d9e9bfbad19047a9a6fddc5a3624
    lib/range_weights.nex f5372e950cb7ce5b3482c13ca576fa4b44dda155
    lib/byte_bpe.nex 03fa97242b01a3ffc0d1fab2d4780d18918759ad
    lib/online_attention.nex 9addf1b732a118329fafe96d373fb6d7407664af
    lib/modern_flow_range.nex 69703f9b4df63c72a56d5d75c85ff231040fed88
    lib/modern_flow_feature_major.nex 1ee80269ef5c3ca032c504c68af39e75ddf530d4
    lib/modern_flow_tiled_projection.nex 297fb252ab56db04c5e6a56e478324d735dca0e7
    tools/creator_klein_packed_projection_check.nex 6ed2a6fab0ad87e01940483384555ea302cc8ed7
    tests/klein_native_packed_projection_check.py a941103a86742877e33e12329dbfef5a3d4c72b5

Earlier documents stating that no local runtime was available describe
their earlier author environment. This evidence supersedes that
specific limitation for these focused tests only.
