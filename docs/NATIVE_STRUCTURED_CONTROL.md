# Structured native control flow — candidate

The standalone compiler accepts `if lhs < rhs { ... } else { ... }`
and `while lhs != rhs { ... }`, with all six signed i64 comparisons.
The bodies may assign existing variables or contain nested structured
control flow. New declarations inside bodies are deliberately rejected
to preserve definite assignment without a general data-flow analysis.
A single final return is required. Conditions are comparisons, not
arbitrary bool expressions. Nesting is limited to eight blocks.

The IR encodes structured delimiters rather than arbitrary jump offsets.
A validation pass checks nesting, operand depth, local initialization,
and statement boundaries before emitting. The lowering pass patches
only offsets produced by its own code emission. It uses signed ARM64
conditional branches with the inverse condition and unconditional
branches for else and loop back edges. Capacity errors are propagated;
output is discarded on failure.

The driver still accepts up to 256 input bytes and 504 output bytes
(316 instruction bytes). Tests execute actual ELF files produced by the
standalone ARM64 compiler under QEMU, checking independently specified
results, zero-iteration loops, signed comparisons and syntax rejection.
macOS CI cross-compiles the driver; no Darwin syscall claim is made.
Not a full language implementation or compiler fixed point.

## Review hardening

A pending LOOP marker admits only literal, local-read and arithmetic IR
until WHILE_TEST. The verifier rejects assignments and nested statements
in that position even if their operand stack balances. Branch patching
checks alignment and the supported condition range. Regression cases
exercise malformed IR directly, not only parser-generated code. A fixed
seed adds 48 signed comparison cases against Python integer predicates.
These tests are not a proof of total compiler correctness. Input/output
buffers must be distinct; aliasing is still a caller precondition.
