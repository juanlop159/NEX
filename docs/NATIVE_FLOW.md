# Native control flow (experimental)

This branch extends the NEX-written Mach-O emitter with a worklist-based
control-flow analysis. At each reachable instruction it tracks stack types and
local definite assignment; joins require equal stack types and compatible
initialized locals. The analysis rejects unsupported reachable operations.

Native i64 arithmetic now includes checked division and remainder. Comparisons
produce 0/1 booleans. Conditional and unconditional branches are backpatched
with checked AArch64 relative offsets. `if`, `else`, `while`, logical
short-circuit and multiple returns are supported. The signed quotient truncates
toward zero; `INT64_MIN / -1` traps, `INT64_MIN % -1` is zero.

This remains a one-function, bounded subset, not a complete static type
system. All nonliteral calls, arrays, strings as runtime values, floating-point
arithmetic and I/O are unsupported. The native output is a relocatable Mach-O
object, which still requires the macOS linker. The compiler itself still runs
on the Go bootstrap VM. No claim of full self-hosting at native machine level.

## Reproduce

From a temporary working directory with the preview compiler installed:

```sh
cp /path/to/nex-lang/examples/native_flow.nex native-input.nex
nex run /path/to/nex-lang/core/native.nex
xcrun clang -arch arm64 native.o -o native
./native; echo $?
```

Expected status: 21 (Euclid's GCD of 1071 and 462). The user does not need Go;
the native demo linking step needs Xcode command line tools. The main compiler
installation remains a separate issue from a fully Go-free implementation.

## Verification

`python3 tests/native_sim.py` independently interprets the emitted instruction
subset against Python exact integer arithmetic. `tests/native_mac.sh` uses
Apple Silicon CI for native object linking and execution. Simulation is not
proof of hardware behavior. Do not merge until the native and regression
checks pass; do not promote this branch as a signed release.

The single-function limit described above is historical; see [native functions and recursion](NATIVE_CALLS.md) for the current source.
