# Native expression emitter — stage 2 candidate

`core/native_expr_emit.nex` validates a postfix expression stream and
generates an AArch64 function directly into a caller-owned byte buffer.
It uses the existing instruction encoding contract but does not invoke
the hosted emitter. The stack frame depends on the maximum operand
depth. Overflow and division guards match the checked integer backend.

The output is raw function instruction bytes, not an executable file.
A valid result is its byte length. Malformed streams return -2, insufficient
output returns -4, and operand depth above 32 returns -5. The input and
output must be distinct buffers. Discard partial output on failure.
The input parser and emitter are still initially compiled by the hosted
compiler. No executable-memory mapping or self-modifying code is used.

Tests compare exact instruction bytes to the current hosted compiler's
payload, execute the reference signed Mach-O/ELF, and check malformed IR.
This demonstrates equivalent machine-code generation for a small
expression subset, not a standalone compiler or a general equivalence proof.
File I/O, image construction in native code, symbols, statements and
general allocation are still required.
