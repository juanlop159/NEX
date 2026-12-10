# Bounded encoded weight cache

lib/tensor_cache.nex implements a deterministic LRU for one immutable
Safetensors checkpoint. nrc_open(path,budget,slots) validates the header
and takes a logical encoded-byte budget (0..16 MiB) and 1..1024 entries.
nrc_bytes plans each request against the stored header and returns an
immutable string. nrc_load additionally decodes a fresh numeric array.
Exact chunk keys are absolute offsets and byte lengths, so overlapping
but nonidentical requests are distinct. Oversized chunks bypass the cache.
Entries are evicted before reading a cacheable miss. nrc_clear releases
retained entry references without resetting the historical counters.

nrc_stats returns a copy of [resident encoded bytes, hits, misses, evictions,
bytes read on misses, bypasses]. Header/size reads are not counted. Counters
are exact binary64 integers and refuse overflow. Budget zero disables
retention. Each call checks file size, but same-size replacement or writes
are not detected. Only trusted, immutable local model files and unmodified
session handles are supported; do not expose these mutable lists to
untrusted callers. No concurrent access, prefetch, authentication or
persistent descriptor is implemented. Returned strings can outlive cache
entries; GC retention, decoded arrays, caller aliases, metadata and OS
cache are outside the logical budget. This is not a process RSS ceiling.

The hermetic fixture checks exact LRU ordering, independent decoded arrays,
entry count and byte caps, oversized bypass, zero budget, clearing and
six refusals including nonfinite data and truncation. Registered for all
three execution routes. No speedup or physical SSD bandwidth is claimed.

## TAESD session integration

ta_decode_cached(cache,x,h,w,scalar_only) reuses a trusted nrc_open session
across reconstructions. Existing ta_decode and ta_decode_file entrypoints
retain their prior policies. The hermetic TAESD kernel fixture checks that
two loads of the same convolution weight read only 216 encoded bytes, and
that mutating the first decoded numeric array does not alter the second.
The optional real-checkpoint runner uses an 8 MiB budget and 128 slots,
expects 67 misses on the first reconstruction and 67 hits on the second,
no evictions or additional weight-byte reads, exact scalar output equality
and the existing independent FP64 and PNG gates:

    python tests/taesd_check.py --weights /tmp/taesd_decoder.safetensors \
      --nex bin/nex-darwin-arm64 --storage cache --repeats 1 \
      --report /tmp/nex-taesd-cache.json

The cache runner performs TWO decodes per NEX process, whereas whole/range
perform one. The report labels this explicitly. Its total runtime cannot
be compared directly with single-decode timings, and the independent
PyTorch reference still performs one decode. Counters measure requested
tensor bytes, not physical SSD I/O. This optional real-weight test has
not been executed at the time of implementation.

## Equal-workload cache benchmark

The dedicated IMAGE pretrained workflow now runs taesd_cache_ab.py on both
platforms. It holds the same executable, program, model, input and decoder
graph constant, and compares retention disabled (budget 0) with LRU enabled
(8 MiB, 128 entries). Each fresh process performs exactly two decodes; the
first and second outputs must agree exactly and match the independent FP64
reference and PNG oracle. Every invocation also emits all six counters.
The Python oracle derives total encoded payload bytes from the pinned
Safetensors file itself and requires 134 misses/zero hits without retention
versus 67 misses/67 hits with retention, and half the logical weight bytes
requested. Three alternating pairs follow one warm-up per policy. Reported
RSS and wall time include startup and both decodes; OS page cache, header
reads and physical disk traffic are not represented by the cache counters.
The harness reports speedup without requiring a performance improvement.

Run manually with a built hosted NEX and pinned weights:

    python tests/taesd_cache_ab.py --weights /tmp/taesd_decoder.safetensors \
      --nex bin/nex-darwin-arm64 --pairs 3 --report /tmp/cache-ab.json

## Validated index reuse

The trusted session now keeps its validated descriptor index in addition to
the original header. nrc_bytes and nrc_load use nw_plan_index with that
index; nrc_load decodes the returned bytes without a second header parse.
The session must still be immutable except for the library's own cache
operations. Internal indexed planning/fetch helpers are not an untrusted
input API; public nw_plan_chunk and nw_decode_chunk retain full header
validation. nrw_open retains its original two-element return shape;
nrw_open_index is the internal three-element form. TAESD and range GEMM
reuse that validated index rather than reparsing immediately after open.
File-size checks, bounds, finite decoding, cache counters and eviction
policy are unchanged. This reduces repeated metadata work, not necessarily
physical disk traffic or peak RSS. The cache fixture compares all 31 valid
nonempty subranges of its four finite tensors against independent strict
header planning and decoding, plus three additional invalid requests.
