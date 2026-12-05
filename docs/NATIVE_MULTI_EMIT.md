# Standalone multi-function ARM64 compiler — candidate

The new Linux driver `examples/native_multi_cli.nex` compiles a bounded
translation unit containing up to 32 functions. Parameters are explicit
i64 values (up to eight, including local-slot limits). The frontend resolves
calls and the backend validates resolved instruction widths, operand depth,
argument count and initialized slots. The entry function is laid out first.

A first emission pass records aligned code offsets; a second emits BL
instructions to those offsets and checks that no function's size changed.
Arguments are loaded into x0..x7, the return value is taken from x0, and
the existing frame record preserves x29/x30. Caller operands remain
in stack slots. All frames are 16-byte aligned. No linker, executable
memory mapping or Go invocation is involved in a run of the resulting
compiler. The initial bootstrap build still uses the existing host.

Source, IR and code bounds in the current candidate are 2024, 2040 and 1792 bytes respectively;
the ELF output is at most 1980 bytes. Main is not callable. Recursion is
supported by ordinary calls, not guaranteed to terminate or tail optimized.
The body grammar still requires a final top-level return; reference
parameters, imports and general memory are not supported. The separate single-function CLI remains unchanged.

The test suite runs compiler output under QEMU, checks independently
specified results (forward/backward calls, nested operands, recursion,
mutual recursion, eight arguments and calls in loop conditions), decodes
BL targets and checks deterministic bytes. macOS cross-builds the Linux
driver. Human review of ABI and control-flow invariants remains pending.

Integration note: this candidate preserves the single-function diagnostic
state API and fixes a false positive in the hosted list-layout check
exposed by compiling the new emitter. The initial CI run rejected the
emitter before execution; subsequent validation must pass on the combined
main baseline before integration. The original multi-function CLI returned status codes only.

## Nested return candidate

The verifier accepts opcode 49 only in multi-function structured bodies
with one operand and no pending loop condition. Lowering restores the
same frame and x29/x30 as the final return, using a small shared emission
helper. Each early return has its own emitted epilogue; no common-epilogue
optimization is claimed. Tests execute recursive base cases, both branch
paths, returns inside loops and untaken division-by-zero paths. A final
top-level return remains required and no all-path return inference is used.

## Wider translation-unit directory candidate

The function directory, IR verifier and two-pass layout now admit up to 16 functions. The directory and index use 192 and 64 bytes. ABI argument and local-slot limits remain eight; that directory change did not enlarge the source, IR or ELF bounds. A 16-function call chain exercises the high slot and backward calls; a 17-function unit must fail without emitting any ELF. This is a bounded bootstrap step, not arbitrary-size compilation.

## Diagnostic candidate

The standalone Linux CLI reuses NEX-written bounded stderr formatting and checked writes. Directory and body parsers share an initialized state; unresolved call errors record the call-name span. Diagnostic line numbers count preceding newline bytes rather than using a per-body lexer counter. Source/IR errors return status 2 with no executable on stdout; input limits return status 1. Backend failures do not claim source locations. The public non-diagnostic entry points remain available. The resolver also rejects truncated literal and local instructions before advancing. This candidate is stacked on the wider directory and requires full CI.

## Scoped scalar storage and discarded results candidate

The verifier tracks currently initialized slots separately from the frame's
high-water mark. Each IF and LOOP saves the current slot count; ELSE and
block exits restore that count. The frame is sized for the peak live locals,
not the final scope. Branch-local values cannot be read after a join.
DISCARD (50) requires a single operand and emits no instruction: the call
still executes and its return slot becomes dead. No heap or reference
lifetime support is implied. Tests cover lexical rejection, branch and loop
reuse, recursive early return with a local and standalone calls.

## Short-circuit lowering candidate

Comparison values use CMP and CSET; AND skips its RHS when the left value
is zero, OR skips it when nonzero. Both paths meet at the same operand
slot. The verifier requires balanced logical joins, one operand at each
join, two at comparison, and no statement inside an open logical region.
Tests cover both short-circuit directions with a division-by-zero RHS,
AND precedence, evaluated RHS, signed comparisons and loop re-evaluation.

## Bounded region capacity candidate

Without changing the hosted allocator or the 2048-byte frame region,
the multi-function CLI accepts up to 2024 source bytes (2032 with header,
plus 16 for the one-byte overflow probe). The preceding capacity step fit 192 + 1768 + 64 + 24 header bytes
into one 2048-byte region. The following step separates those lifetimes. The code buffer and
ELF maximum stay at 1792 and 1980 bytes. Exact-boundary input must yield
identical ELF, oversized input must fail before compilation, and separate
IR/code limit errors must emit no partial executable. The legacy CLI
retains its original 1024-byte input limit. These are bounded capacity
improvements, not general allocation or support for arbitrarily large units.

## Separate frame regions and 32-function layout candidate

The directory (384 bytes) and index (128 bytes) remain owned by the outer
compile function. A helper borrows both and owns its own 2040-byte IR
buffer (2048 with header). No borrowed pointer escapes its owner's frame.
A compact u16 offset table replaces function offsets in the bounded layout
list, allowing 32 functions without changing the argument/local ABI.
The emitter validates the output size against its u16 offset contract.
The code buffer and ELF size remain unchanged, so the number of functions
and their cumulative code size are separate limits. Tests preserve the
16-function case and add a 32-function call chain, exact high-slot IR and
rejection of a 33rd declaration. This is not a general heap or self-build.
