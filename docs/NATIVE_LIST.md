# Local native lists — experimental

The checked native subset now supports local lists of exact i64 values.
A list reserves 264 bytes in its function frame: an eight-byte length
followed by 32 eight-byte element slots. Aliases within that frame share
the same header. Elements are only readable after they have been pushed.

Supported: list(), push(a,i64_value) as a statement, pop(a), i64(len(a)),
a[i64_index] and indexed assignment. Negative or out-of-range indices,
empty pop and full push trap before touching invalid memory. Allocation
sites spanning a backward branch are conservatively rejected. Functions may borrow lists through typed parameters. Returns are scalar.
See [the native ABI](NATIVE_ABI.md) for lifetime and tail-call rules. The frame limit is 4,080 bytes.

This is deliberately a bounded native subset, not a general heap or
garbage collector. The interpreter's lists are dynamically resizable.
A native program that exceeds the local capacity is rejected at runtime
instead of silently changing memory. The compiler remains hosted.

Tests cover exact values, aliasing, recursive frames, dynamic length,
bounds, underflow, capacity and rejected escapes. The instruction
simulator and Apple Silicon tests validate both success and trap paths.
