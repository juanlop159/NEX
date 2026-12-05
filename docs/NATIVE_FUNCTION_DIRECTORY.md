# Native function directory — stage 1 of multi-function compilation

A first-pass scanner collects declarations before any body is compiled.
This separates name resolution from declaration order and permits a later
call-lowering pass to resolve forward calls and mutual recursion. The
directory is not yet connected to the standalone executable driver.

`native_function_directory(src:bytes,n:i64,table:bytes):i64` accepts a
translation unit of up to eight functions, explicit i64 parameters
(up to eight each), optional i64 return annotation, and exactly one
zero-argument main. It validates duplicate function and parameter names,
reserved names, signature delimiters and balanced body braces, ignoring
braces in strings/comments. It does NOT validate the statements or
expressions inside a body. Body brace depth is bounded to 32.

Each 12-byte record is little-endian: five u16 offsets (name start,
name end exclusive, fn start, opening brace, closing brace end
exclusive), then arity u8 and reserved zero u8. Offsets address the
original bytes, not copied names. Source length is checked before
scanning. The caller supplies distinct source and output buffers and
discards partial output on failure. Return values are count >= 1,
-1 lexical error, -2 invalid directory grammar, -4 output capacity,
-5 compiler limit. The native compiler's current memory regions
impose smaller practical limits than the u16 format.

`native_find_function` validates name spans before comparing and returns
the record index, -6 if absent, or -2 for malformed bounds. It does not
validate other record fields. It is not a general untrusted-object
verifier.

The separate tests construct expected records from known byte spans
using Python struct packing, then compare every byte inside signed
Mach-O and ELF test programs. They test declaration order, braces in
strings/comments, offsets beyond 255, limits, duplicate names and
corrupted lookup spans. Passing these cases is not a full grammar proof.

Next gate: parse bodies against this directory, bind parameter slots,
represent calls and returns, validate arity, emit BL relocations and
execute real multi-function outputs. General native self-hosting is
not established by this directory alone.
