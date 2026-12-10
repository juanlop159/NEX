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
