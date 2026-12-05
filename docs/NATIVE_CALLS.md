See [native signatures and borrowing](NATIVE_ABI.md) for the extended ABI.

# Native functions and recursion — FORGE candidate

The native compiler now accepts multiple functions with zero to eight i64
arguments and an explicit i64 return. Calls pass values in x0–x7 and return in
x0. Each function saves x29 and x30 in a 16-byte frame record, then reserves
only the aligned space needed for its locals and maximum operand-stack depth.
Internal calls are patched as PC-relative BL instructions. The main function
is emitted first so that the existing Mach-O symbol table stays valid.

Try `examples/native_calls.nex` using the same native-input.nex / native.o /
xcrun clang workflow as before. Expected process exit status: 144.

Limitations: no runtime strings, arrays, floating point, external calls,
stack arguments, native memory management, or recursion depth guard. Excessive
recursion may exhaust the OS stack. All functions in the source are validated,
including unused ones. The object still needs the Apple linker and the
compiler itself still uses the bootstrap runtime.

Validation: the independent instruction simulator checks calls, argument
order, nested calls, recursive return addresses, signed 64-bit results and
rejected programs. Apple Silicon CI checks actual execution. Neither suite
proves complete correctness. Do not release until both pass.
