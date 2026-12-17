# Exact byte-lane acceleration of feature-major sidecar verification

Host-only optimization of the existing safetensors packer. No change to
model weights, packed file layout, inference arithmetic or precision.

The previous finite test unpacked every word into a Python integer and
checked its exponent. The byte-lane test examines F16 exponent bits in
one high-byte lane, or combines the upper exponent bits and the adjacent
high bit for BF16/F32 using exact integer AND. Partial words and
nonfinite encodings are rejected. No floating-point conversion is made.

The inverse layout check compares every byte of each source row to the
corresponding strided byte lane in the packed slab. It does not create a
Python object for each individual weight or reconstruct rows by joining
per-element byte strings. Full file digest, descriptor, immutable file
stamp, no-overwrite and atomic publication checks are retained. The
production slab remains at most 1 MiB; temporary byte lanes and exact
integer buffers remain bounded by slab size. This is transitional host
code, not a new NEX-native numerical kernel.

## Executed Linux evidence

    python3 -B tests/feature_major_bytes_check.py
    python3 -B tests/feature_major_pack_integration_check.py

Both tests ran successfully in the author environment with the exact Git
blobs:
- tools/feature_major_bytes.py 767a4b52c75d31a0ca385f0a6cb08d1ce820d6d9
- tools/pack_feature_major.py 8ef99f84267aac03fce0f53965c7f59e7777dfd2
- tests/feature_major_bytes_check.py 0ad1c295e53072e827d4a4abbbce3b0090ef4248
- tests/feature_major_pack_integration_check.py bd160fef5e5f82f4e03b539d3ef0367b5d83d580

The first test compared all 65,536 binary16 patterns for each of BF16 and
F16, and 2,048 F32 sign/exponent/mantissa samples (133,120 comparisons).
It detected all 744 individual byte corruptions in independent matrices.
A 786,432-byte synthetic slab produced median reference 100.415 ms
versus 4.999 ms optimized, about 20.09x for in-memory verification.

The second test used the actual production pack/verify functions on
1,077,258 bytes of synthetic weight payload across all three dtypes and
multiple slabs. The reference and optimized sidecars and digest reports
were byte-identical. Mutation, alias, overwrite, and nonfinite input
refusals passed; failure did not publish a partial destination.
Alternating trials of the actual verify function (three per route)
included local file reading and SHA-256:
reference seconds [0.173573, 0.164168, 0.170845];
optimized seconds [0.013740, 0.019689, 0.017025].
Median ratio 10.04x. This is a small synthetic host microbenchmark with
warm local files, not multi-gigabyte model verification or inference.
No claim of end-to-end image generation acceleration follows.

The staged CI now runs both controls, and the prompt/stage source
identity explicitly includes the new verifier module. Full candidate
Linux and Apple Silicon CI remains required before integration.
