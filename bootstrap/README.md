# nexc0 — native self-hosting seed compiler

`nexc0` is a compiler for **NEX-0**, the bootstrap subset of NEX, written in
NEX-0 itself. It emits ARM64 executables directly: a Mach-O image with an
embedded ad-hoc code signature for macOS, or a static ELF for Linux. No Go,
C compiler, assembler or linker participates once the first native binary
exists.

```sh
sh bootstrap/bootstrap.sh macos /tmp/nex-boot     # or: linux
# afterwards, with no hosted runtime:
/tmp/nex-boot/nexc3 macos hello bootstrap/main.nex   # nexc0 <target> <out> <entry.nex>...
```

| Stage | Runs on | Produces |
|---|---|---|
| 0 | hosted NEX VM (`bootstrap/stage0.nex` + `rt_vm.nex`) | `nexc1` |
| 1 | `nexc1`, native | `nexc2` |
| 2 | `nexc2`, native | `nexc3` |

The gate is `nexc1 = nexc2 = nexc3`, byte for byte. Stage 1 compiling to the
same bytes as stage 0 means the native code generator reproduces the hosted
VM's semantics on a 1 250-line real program (120 functions), including SHA-256 page hashing
implemented twice (the VM uses `lib/sha256.nex`, native code `rt_native.nex`). VM numbers are binary64,
so the float intrinsics are the hosted operations themselves on stage 0
and single A64 instructions natively; both round to nearest even.

## Evidence (5 December 2026)

Measured locally on Apple M4 (macOS) and on Linux ARM64 (Docker), then in CI:

- macOS: `nexc1 = nexc2 = nexc3`; `codesign --verify --strict` accepts the
  signature written by NEX. Stage 0 takes about 9 s on the VM (most of it
  hashing pages); each native stage compiles the compiler in about 15 ms.
- Linux ARM64: the same fixed point for ELF.
- Cross-platform: the compiler running on Linux emits the macOS image that
  is byte-identical to the one emitted on macOS, and VM stage 0 emits the
  same image as native code for the non-host target.
- `tests/bootstrap_native.py` (CI on both platforms): fixed point; image
  structure parsed independently and every Mach-O page hash recomputed with
  `hashlib`; 27 VM/native-identical conformance lines plus 9 full-width
  64-bit checks; 400 random expressions against a Python i64 oracle;
  600 binary64 operations bit-identical to a Python oracle (subnormals,
  ±0, ±∞, NaN); 33 faults that must trap and 11 boundary cases that
  must not; 24
  diagnostics with file, line, status and no partial output; module
  diamonds, cycles and `..` paths.

Exact hashes depend on the source revision; CI recomputes them every run.

## NEX-0

NEX-0 is a strict subset of NEX syntax, chosen so the same source runs on the
hosted VM and natively.

- Top level: `fn name(a, b) { ... }` (at most eight parameters) and
  `use "relative/path.nex";`. Paths resolve against the including file,
  are normalised and load once, so diamonds and cycles are harmless;
  absolute paths are rejected, as on the VM.
- Statements: `let x = e;`, `x = e;`, `f(...);`, `return e;`,
  `if e { } else { }`, `while e { }`. Variables are function-scoped and
  cannot be redeclared, as on the VM.
- Expressions: decimal integer literals (full signed i64 range), string
  literals, calls, `( )`, unary `-` and `!`, `* / %`, `+ -`, comparisons,
  `&&` and `||` (short-circuit, result 0 or 1).
- Values are 64-bit integers. `+ - *` and unary `-` trap on overflow;
  `/` and `%` truncate like ARM64 `SDIV` and trap on zero divisors and on
  the one overflowing quotient.
- String literals support `\n \t \r \\ \" \xHH`. Their value is an
  address; read them with `sbyte(s, i)` (bounds-checked) and `slen(s)`.

### Memory and system intrinsics

| Intrinsic | Meaning |
|---|---|
| `mem_new()` | handle for the program arena (16 000 000 bytes, zero-filled) |
| `ld8(m,a)` `st8(m,a,v)` | byte access; `v` must be 0–255 |
| `ld64(m,a)` `st64(m,a,v)` | little-endian 64-bit access |
| `div band bor bxor shl shr` | truncating division and bitwise operations; shifts 0–63 |
| `sys_argc(m)` `sys_arg(m,i,dst,max)` | command line, copied NUL-terminated into the arena |
| `sys_open(m,path,kind)` | `kind` 0 reads; otherwise create/truncate with mode 0755 |
| `sys_read` `sys_write` `sys_close` | `(m, fd, addr, count)`; results are a count or `-errno` |
| `f_int f_trunc` | i64 → binary64 (round to nearest even); binary64 → i64 truncating, trapping on NaN or out of range |
| `f_add f_sub f_mul f_div f_sqrt` | IEEE-754 binary64 on bit patterns, round to nearest even; Inf and NaN propagate |
| `f_floor f_neg f_abs f_lt f_le f_eq` | floor (keeps −0), sign operations, ordered comparisons (false for NaN) |

Every arena access is checked against the arena bounds before it happens.
The last eight bytes can be read but never written, so a path handed to the
kernel always ends in NUL inside the arena. Failed checks execute
`brk #code` (1 overflow, 2 division by zero, 3 arena bounds, 4 byte value,
5 string bounds, 6 shift, 7 argument index, 8 float conversion), which the OS delivers as
SIGTRAP. Programs keep byte regions and word regions separate; the VM arena
stores one value per cell, and that discipline makes both representations
observe identical values.

## Code generation

A single recursive-descent pass emits A64 words: expression results in `x0`,
operands on the stack, locals in the frame at `x29 - 8(k+1)`, arguments in
`x0`–`x7`, calls resolved by a fixup table after parsing. The arena base,
size and limits live in callee-saved registers `x23`–`x28`, set by a short
entry stub (`LC_MAIN` on macOS, `_start` on Linux). macOS system calls use
`svc #0x80` with the carry flag converted to `-errno`; Linux uses `svc #0`.

## Limits — what this is not

- NEX-0 is not the NEX language. There are no float literals, type checking
  between integers and float bit patterns, lists, strings as values,
  structs, closures or garbage collection. The
  full NEX compiler (`core/compiler.nex`) still runs on the Go-hosted VM;
  compiling it natively is the next gate.
- The arena is a fixed static segment, not an OS-backed heap. Exhaustion is
  a bounds trap, not a recoverable error.
- Stage 0 is exact only for values below 2^53 (VM numbers are binary64);
  `nexc0` itself stays in that range, and `rt_vm.nex` stops with an error
  rather than diverge for bit operations outside it.
- macOS raw system calls are not a stable public ABI; Apple supports
  `libSystem`. Imports through dyld are a planned replacement.
- The ad-hoc signature identifies nothing and is not notarization.
- Expression nesting is limited to 200 levels, blocks to 100, locals to 500
  slots per function, the source to 3 000 000 bytes.
