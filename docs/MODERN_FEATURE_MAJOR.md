# Feature-major packed output weights (experimental)

Builds on the independently audited tiled joint-flow reference #129.
The original OI output matrix [dout,di] needs one range read per output
row per selected attention-head or FF feature group. This route stores
a transposed IO copy [di,dout] of selected output matrices, so each
feature group is one contiguous range. It does not change a trained
parameter, numerical precision or the original checkpoint.

## Prepare immutable local files

    python3 -B tools/pack_feature_major.py pack modern-tiled.safetensors modern-io.safetensors linear2.weight
    python3 -B tools/pack_feature_major.py verify modern-tiled.safetensors modern-io.safetensors linear2.weight

Only explicit, selected two-dimensional F16/BF16/F32 tensors are packed.
The bounded converter retains raw bits, including signed zero and
subnormals, and refuses nonfinite encodings. It reads the original
rows in feature slabs, writes a new local safetensors file and verifies
the entire inverse mapping with independent indexing before publishing
without overwrite. Both complete file SHA-256 values are recorded.
The raw slab is at most 1 MiB, not a full peak-memory bound. Conversion
and verification still incur OI range reads; use once and reuse the
immutable sidecar. This is temporary developer-side Python tooling,
not an inference dependency.

The original weights remain required for input projections, norms and
schema checks. The sidecar duplicates selected weights on storage;
a 3072 x 12288 BF16 output matrix adds 72 MiB. There is no quantization,
loss of numerical precision or automatic download. Neither file may
be modified after verification. A trusted caller must verify both
files and pin the reported identities before invoking the NEX
diagnostic. The NEX reader checks sizes/shapes/dtypes and finite values
but does not hash the whole files during inference; same-size
concurrent mutation is outside the trusted immutable-file contract.

## Explicit NEX route

    nex run tools/creator_modern_packed_single.nex 0

Use the same synthetic single-block job and original file as the
existing diagnostic plus the verified IO sidecar in the working
directory. Backend 1 requires the existing optional host. The session
extension is explicit; the normal three-field ne_open session uses
the original OI code. A missing, incompatible or oversized sidecar
fails, with no implicit fallback.

Each selected input feature group must satisfy count*dout <= 1048576.
At the illustrative d=3072, head width 128 and FF group width 256:
- attention output group: 393216 elements (0.75 MiB BF16 raw).
- FF output group: 786432 elements (1.5 MiB BF16 raw).
- logical range requests per output group: 3072 -> 1 for the weight
  payload, excluding header and file-size checks. Same selected bytes.
- decoded FF group is 6 MiB FP64, in addition to the output panel
  scratch and existing activation tiles. This is not an RSS estimate.

The NEX kernel uses the original output panel size, token tiles,
feature groups and backend matrix multiply; it does not change the
reduction grouping. No all-model memory, speed or image-quality
improvement is claimed. The opt-in diagnostics cover the single block and composed stack.
For a packed stack, prepare double-I.io.safetensors from each double-I
original with image.proj.weight, image.mlp_out.weight, text.proj.weight,
and text.mlp_out.weight; prepare single-I.io.safetensors for each single-I
original with linear2.weight. Keep the original readout file unchanged.
Run tools/creator_modern_packed_stack.nex with the original stack job.
Verify every sidecar separately. Publisher checkpoint mapping remains
unvalidated. Do not enable this path by default until measured.

## Evidence gates

    python3 -B tests/modern_feature_major_check.py
    python3 -B tests/modern_feature_major_check.py /absolute/nex
    python3 -B tests/modern_feature_major_check.py /absolute/nex-vision --vision
    python3 -B tests/modern_flow_tiled_stack_check.py /absolute/nex --packed
    python3 -B tests/modern_flow_tiled_stack_check.py /absolute/nex-vision --packed --vision

The first command covers raw finite encodings, ragged slabs, mismatch,
nonfinite and overwrite refusals. The runtime commands compare
the actual NEX outputs to the independent dense oracle and exact
original OI result on small synthetic weights, both run and interpret.
Packed stack checks also require identical stdout to the original route.
The developer Linux sandbox ran the exact converter blob against F16,
BF16, F32 finite raw encodings and refusals, plus a 511 x 1027 F16
ragged conversion (524797 elements; pack+verify 0.193 s on that sandbox).
All passed, but this was not the full repository test suite or an
inference benchmark. The runtime checkout was unavailable due to DNS.
Record conversion wall/RSS, end-to-end inference wall/RSS and actual
I/O on Linux and M4, including cold/warm storage and comparable
partitions. The logical read-count change is not a speed benchmark.
No modern publisher weights, codec, text encoder, sampler or learned
video are integrated by this patch.
