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
- OS-backed memory (`docs/HEAP.md`): the same program on the VM and natively
  prints 76 identical checked lines; 38 accesses to unmapped or released memory
  trap and 22 boundary cases do not; `tests/heap_check.py` compares 120 random
  programs with a Python model.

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
| `mem_new()` | handle for the program arena (1 GiB natively, zero-filled and committed lazily by the OS; stage 0 provides the 16 000 000 bytes nexc0 uses). A further 512 MiB of address space sits above it, unreachable until `sys_map` |
| `ld8(m,a)` `st8(m,a,v)` | byte access; `v` must be 0–255 |
| `ld64(m,a)` `st64(m,a,v)` | little-endian 64-bit access |
| `div band bor bxor shl shr` | truncating division and bitwise operations; shifts 0–63 |
| `sys_argc(m)` `sys_arg(m,i,dst,max)` | command line, copied NUL-terminated into the arena |
| `sys_open(m,path,kind)` | `kind` 0 reads; otherwise create/truncate with mode 0755 |
| `sys_read` `sys_write` `sys_close` | `(m, fd, addr, count)`; results are a count or `-errno` |
| `sys_seek(m,fd,offset,whence)` | native-only signed 64-bit seek; whence 0/1/2 (start/current/end); result is new offset or `-errno` |
| `f_int f_trunc` | i64 → binary64 (round to nearest even); binary64 → i64 truncating, trapping on NaN or out of range |
| `f_add f_sub f_mul f_div f_sqrt` | IEEE-754 binary64 on bit patterns, round to nearest even; Inf and NaN propagate |
| `f_floor f_neg f_abs f_lt f_le f_eq` | floor (keeps −0), sign operations, ordered comparisons (false for NaN) |
| `f_fma(a,b,c)` | a·b + c with a single rounding (native only) |
| `wadd wsub wmul umulh ult clz` | two's-complement wrapping arithmetic, high half of an unsigned product, unsigned less-than, leading zeros (native only; never trap) |
| `sys_ticks(m)` `sys_tick_hz(m)` `sys_cwd(m,dst,max)` | monotonic timer counter and frequency; working directory |
| `sys_map(m,bytes)` | OS memory: raises the arena limit by `bytes` rounded up to 64 KiB with a fresh zero-filled region (`mmap`) and returns its offset, or `-22` (size ≤ 0) / `-12` (over the ceiling or refused by the kernel). The limit moves only on success |
| `sys_unmap(m,off,bytes)` | gives the top of the mapped memory back to the OS; the range must end exactly at the limit and lie above the program arena, else `-22`. Released memory is outside the arena again |
| `sys_limit(m)` `sys_cap(m,top)` | the current arena size; lowers the ceiling for `sys_map` to `top` (never raises it: `-1`; never below the limit: `-16`; `-1` as `top` reads it) |

Every arena access is checked against the current arena limit before it happens
(the program arena, plus whatever `sys_map` has added). The last eight bytes
below the limit can be read but never written, so a path handed to the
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
size and limits live in callee-saved registers `x22`–`x28`, set by a short
entry stub (`LC_MAIN` on macOS, `_start` on Linux). macOS system calls use
`svc #0x80` with the carry flag converted to `-errno`; Linux uses `svc #0`.

## Garbage-collected heap (`heap.nex`)

A library in NEX-0 that runs unchanged on the VM and natively:

- **Precise moving collection.** Cheney copying between two semispaces.
  Each record declares its reference fields, so data is never mistaken for
  a pointer; byte strings carry no references. References that must survive
  an allocation live in root slots (handles).
- **Reference integrity.** A per-space start map (one byte per word) marks
  object headers. Every accessor checks that a reference is a live object
  start in the current space and that the field index is in range; stale
  references (after a move), forged addresses (even aligned ones inside an
  object) and out-of-range fields trap. The old space is zeroed after each
  collection.
- **Homeostatic pacing**, the first runtime use of the policy kernels in
  `lib/systems.nex`, `lib/homeostasis.nex` and `lib/recovery.nex`, driven
  only by allocation volume (deterministic, replayable):
  - *feedback*: after each collection the soft limit moves toward an
    occupancy band (250–600 per mille) by bounded steps, within a floor and
    the space capacity;
  - *protection with hysteresis*: entered at high occupancy, left only after
    three consecutive quiet collections;
  - *decompensation and recovery*: when live data plus the request cannot
    fit, allocation returns null (a recoverable error) instead of aborting;
    the critical state is latched until the reserve is available, then
    passes through recovering. `heap_optional` withholds optional work
    while protecting or recovering.

- **OS-backed heaps.** `heap_open` maps a region from the OS and places a heap
  in it; `heap_close` returns it. A refusal returns 0, misuse traps, regions
  nest like a stack. See [docs/HEAP.md](../docs/HEAP.md).

Evidence (`tests/bootstrap_native.py`): workloads identical on VM and native
across 19 moving collections; 3 000 random graph mutations with cycles and
sharing match a Python model across 919 collections; 14 stale, forged or
out-of-range accesses trap; exhaustion returns null and the heap recovers;
the protection trace after release is `protect, protect, normal`.

Measured trade-off on one steady workload (200 live nodes, 40 000
allocations, 888 704-byte spaces): the fixed policy collected once with an
889 KB limit; the adaptive policy collected 29 times with a peak limit of
222 KB and settled at its 56 KB floor. It buys footprint with collections;
it is not faster, and which is preferable depends on the program.

## nexvm

[`vm/`](vm/README.md) is the NEX virtual machine written in NEX-0. Together
with the NEX compiler's bytecode it compiles and runs complete NEX programs
without the Go host: 44 of 44 repository programs match the Go VM, and
`cycle.sh` regenerates the seed compiler, the VM and the compiler bytecode
from each other, byte for byte, with no Go process.

## Limits — what this is not

- NEX-0 is not the NEX language. There are no float literals, type checking
  between integers and float bit patterns, lists, strings as values,
  structs, closures or garbage collection. The
  full NEX compiler (`core/compiler.nex`) still runs on the Go-hosted VM;
  compiling it natively is the next gate.
- The program arena is a fixed static segment (1 GiB of zero-fill virtual
  memory). Above it, 512 MiB of reserved address space can be mapped from the
  OS with `sys_map` and released with `sys_unmap`, last-in first-out; see
  [docs/HEAP.md](../docs/HEAP.md). A heap opened there has a fixed capacity: it
  does not grow, individual objects are not freed except by collection, and
  a stale handle is only caught while its memory is unmapped. Raw arena
  exhaustion is a bounds trap; the heap library turns its own exhaustion
  and an OS refusal into a recoverable null. The heap uses semispaces (half
  the region idle) and needs explicit root handles; there is no generational
  or concurrent collection.
- Stage 0 is exact only for values below 2^53 (VM numbers are binary64);
  `nexc0` itself stays in that range, and `rt_vm.nex` stops with an error
  rather than diverge for bit operations outside it.
- macOS raw system calls are not a stable public ABI; Apple supports
  `libSystem`. Imports through dyld are a planned replacement.
- The ad-hoc signature identifies nothing and is not notarization.
- Expression nesting is limited to 200 levels, blocks to 100, locals to 500
  slots per function, the source to 3 000 000 bytes.
