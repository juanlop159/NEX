# NEX native preview — 0.0.10

`core/native.nex` is a NEX program importing the existing NEX frontend. It lowers a restricted straight-line bytecode subset into AArch64 instruction words, encodes a Mach-O ARM64 object file, and writes bytes using the existing host file primitive. No C source or assembly text is generated. The object has no references to the Go host or bytecode VM. The Apple linker supplies the process entry/exit ABI; the host compiler and normal NEX programs still use the bootstrap VM.

## Contract

One `fn main()` with no parameters, at most 128 local slots and 128 expression stack slots. Explicit `i64` literals (decimal strings for large/negative values), initialized locals, assignments, checked `+`, `-`, `*`, unary negation, explicit `return`. Reject unsupported instructions on the reachable straight-line path. Signed overflow traps via BRK; output status is the process's low 8 bits, not an arbitrary-width printed value. No calls other than literal `i64`, no control flow, floating point, arrays or IO. This is a compile-time subset type check, not the general static type system.

## Apple Silicon demo

After installing the preview, from a clean working directory:

```sh
cp "$(nex home)/examples/native.nex" native-input.nex
nex run "$(nex home)/core/native.nex"
file native.o
xcrun clang -arch arm64 native.o -o native
./native; echo $?
```

Expected exit status: `42`. Linking requires Apple's existing Xcode command line tools, not Go; ordinary NEX execution and installation require neither toolchain. The compiler does not yet write the final linked executable directly.

## Validation

`python3 tests/native_sim.py` (Linux maintainer-only) generates 57 objects and independently simulates the supported instruction subset against exact Python integer arithmetic, including overflow. LLVM's Mach-O disassembler identifies the generated `_main` and expected instructions. This is not physical ARM64 execution. `sh tests/native_mac.sh` runs the native objects on an Apple Silicon CI runner; consult actual workflow status. Stack alignment follows the Apple ARM64 ABI (16 bytes). No performance claims yet.

## Later native capabilities

The original 0.0.10 preview contract above is historical. The current source also supports [control flow](NATIVE_FLOW.md) and [native functions and recursion](NATIVE_CALLS.md).
