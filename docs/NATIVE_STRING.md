# Native immutable byte strings (candidate)

The native integer subset gains string literals stored in the current
function frame. The layout is an eight-byte length followed by packed
bytes, rounded up to an eight-byte boundary. No terminating NUL is needed.
Literals initialize on function entry, including literals referenced in
loops. Local aliases share immutable storage. Each literal is limited
to 1,024 bytes; the combined function frame still has a 4,080-byte cap.

Use `i64(len(s))` and `i64(s[i64(index)])`. Indexing reads bytes (UTF-8
for source text), not Unicode code points. Negative and out-of-range
indices trap before reading. Functions can borrow immutable strings through typed parameters.
See [the native ABI](NATIVE_ABI.md). String returns are rejected. Dynamic concatenation, slicing, heap allocation,
and native file I/O are not implemented.

Tests compare byte lengths and bytes to an independent UTF-8 oracle,
exercise empty strings, NUL bytes, local aliases, loops and bounds.
The ARM64 encodings for STRB, LDRB and ADD were checked with an
independent assembler. Hardware and direct executable tests gate merge.
