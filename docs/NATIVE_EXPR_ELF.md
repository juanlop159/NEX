# Native ELF image pipeline — stage 3 candidate

`native_compile_elf(src:bytes,out:bytes):i64` composes the native lexer,
expression parser, checked ARM64 emitter and ELF writer into one pipeline.
The compiled pipeline runs as native ARM64 code; all four stages are
written in the current native subset of NEX.

The caller supplies distinct buffers. Success returns the exact byte
length of a valid little-endian ELF64/EM_AARCH64 image. Failure propagates
the parser and emitter's negative statuses. The output is bounded by the
current 504-byte buffer contract; the 188-byte ELF header and entry stub
leave at most 316 code bytes. No file I/O, executable memory mapping,
dynamic loader or external linker is invoked by the pipeline. A caller
must discard partial output after failure.

Tests compare the complete generated image in a natively executing driver
against the existing hosted image and an independent Python struct layout.
The reference images execute on Linux ARM64 (via QEMU on CI) or the equivalent
Mach-O executes on Apple Silicon. Matching byte sequences establish the
limited equivalence, not universal correctness. This is an in-memory
compiler pipeline, not yet a command-line standalone compiler. A native
Mach-O serializer, native OS I/O, larger source/code storage, full grammar,
symbols, and a native compiler fixed point remain open.
