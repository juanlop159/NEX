# OS-backed memory and heap lifetimes

Scope: NEX-0, the bootstrap subset compiled by `bootstrap/nexc0.nex`, and the
library `bootstrap/heap.nex`. Nothing here changes the full NEX language, the
Go-hosted compiler or the NEX bytecode VM. Evidence is `tests/bootstrap_native.py`
(section "OS-backed memory") and `tests/heap_check.py`; counts below are the ones
those programs print.

## What it is

NEX-0 programs can now ask the operating system for memory while they run,
give it back, and fail in a way they can handle.

**The arena is a reservation.** The loader gives every program 1 GiB of
program arena plus 512 MiB of further address space above it. The generated code
treats the extra 512 MiB as if it did not exist: every load, store and system
call checks the offset against a *limit* kept in registers (`x27`, with
`x26 = x27 - 8` and `x23 = x27 - 16` derived from it), so an access above the
limit executes `brk #3`, exactly like an access past the end of the old arena.

**Four intrinsics move the limit** (see the table in `bootstrap/README.md`):

| Call | Effect |
|---|---|
| `sys_map(m, bytes)` | `mmap` (Linux 222, macOS 197) over the reserved range with `PROT_READ\|PROT_WRITE`, `MAP_FIXED\|MAP_PRIVATE\|MAP_ANON`. Size rounds up to 64 KiB. Fresh pages are zero. On success the limit rises and the old limit is returned. `-22` for size ≤ 0; `-12` over the ceiling or when the kernel says no. |
| `sys_unmap(m, off, bytes)` | Gives the top of the mapped memory back: the range must end exactly at the limit and lie above the program arena (`-22` otherwise). The pages go back to the OS and the limit drops. |
| `sys_limit(m)` | The current arena size. |
| `sys_cap(m, top)` | Lowers the ceiling `sys_map` may not cross (a quota the program, or a supervisor above it, sets for itself). It cannot be raised (`-1`) nor put below the limit (`-16`); `-1` as `top` reads it. |

Release is `mmap(PROT_NONE, MAP_FIXED)` over the range rather than `munmap`. It is
one atomic call that frees the pages and keeps the address range reserved, so a
later `MAP_FIXED` can never land on a mapping somebody else created in a hole.
The same reason is behind a detail of `sys_map`: Linux unmaps the old pages
*before* it charges the new ones, so a refused commit can leave a hole; on
failure `sys_map` re-reserves the range before returning the error.

**The heap uses it.** `heap_open(m, bytes, roots, adaptive)` maps a region and
runs `heap_init` inside it; `heap_close(m, h)` unmaps it. Failure has two shapes
and they are kept apart:

- *refusal* (the ceiling or the kernel says no, or the size could never fit):
  `heap_open` returns `0`, nothing changes, the program degrades (the shipped
  test backs off to a smaller heap). A full heap already returned `0` from
  `heap_alloc` and recovers through the supervisor modes of `HOMEOSTASIS.md`;
  that is unchanged.
- *misuse* (negative size, no root slots, a heap too small to hold one
  semispace, closing something that is not an open OS-backed heap, any access
  after release): a trap.

**Lifetimes are a stack.** Only the most recently mapped region can be released,
so heaps nest. `heap_close` on an older heap returns `-22` and leaves it open.
Once a region is released, any access through the handle or through a reference
into it is above the limit and traps; the memory itself is `PROT_NONE`, so even
an unchecked access would fault.

**The VM simulates it.** `bootstrap/rt_vm.nex` implements the same four calls
with the same results, rounding, errors and zero-filling, over a second VM array
(the host caps one array at 16 000 000 cells, so the VM arena became a list of
three arrays). It has no operating system: it is a model of the contract, and
the differential tests exist to hold the two together.

## What is checked, and how

`python3 tests/bootstrap_native.py` (the CI step that already existed):

- the seed fixed point `nexc1 = nexc2 = nexc3` still holds on macOS and Linux;
  both images carry the 512 MiB reservation, which the independent image parsers
  check;
- one program (`bootstrap/tests/heap_os_test.nex`) runs on the hosted VM and
  natively and must print the same 76 checked lines: rounding to 64 KiB, the
  ceiling, mapping until refusal, stack-ordered release (wrong offset, wrong
  size, size 0 and −1, the top of the program arena), zero-filled reuse, heap
  workloads over 19 moving collections inside an OS heap, exhaustion and recovery
  in an OS heap, refusal of oversized / 1 TiB / 2^62 / max-i64 heaps, back-off, and nesting;
- 38 accesses that must trap (unmapped, one byte past the limit, the last eight
  bytes, a word straddling the limit, released memory, `sys_write`/`sys_read`/
  `sys_open`/`sys_arg`/`sys_cwd` aimed at unmapped memory, heap use after close,
  double close, `heap_close` on a static heap, wild handles, invalid `heap_open`
  arguments): all 38 trap natively and the 33 the VM can express stop with an
  arena-bounds error too;
- 22 boundary cases that must *not* trap (last readable byte and word, last
  writable byte and word, a re-mapped range, suffix release, mapping exactly to
  the ceiling, ceiling edge cases), with identical results on both;
- the 14 stale/forged/out-of-range heap faults, repeated on an OS-backed heap.

`python3 tests/heap_check.py` (new, in CI) does not share code with NEX. A Python
model of the contract predicts what 120 random programs print — about five
thousand results, around 43 % of them refusals — covering zero, negative and
enormous sizes, requests one byte over the ceiling, out-of-order and partial
releases, ceiling changes, read-backs (zero after reuse), heaps that are filled,
collected, exhausted (the exact node count follows from the size) and closed in
and out of order. 60 % of the programs end on an access the model says is
outside the mapped memory and must die by `SIGTRAP` after printing exactly the
predicted lines. The first four also run on the hosted VM with byte-identical
output. As a control, three deliberately broken compilers (rounding off by one,
the release check removed, the ceiling check off by one) were each caught by this
harness.

On Linux AArch64 with Docker, a seccomp profile makes the kernel answer `ENOMEM`
to the program's own commit call; the program sees `-12`, the limit does not
move, `heap_open` returns `0` and execution continues. Without the profile the
same probe fails, so the profile is what the test measured.

![PLATE 007 · HEAP: the reservation, the limit call by call, rounding to 64 KiB, refusals and three nested heaps](../assets/plate-007.png)

PLATE 007 · HEAP draws these measurements. A NEX-0 probe (`art/sketch/plate7_probe.nex`) runs natively with real `mmap` and on the hosted VM; the sheet is refused unless they agree on every record but the reservation, and `tests/plate7_art.py` regenerates the numbers and the picture and checks them against an independent model.

## What it is not

- **Not a general-purpose allocator.** There is no `free` of an individual object
  beyond what the copying collector does, no growth of an existing heap, and no
  heap larger than what was mapped at `heap_open`. Capacity is fixed at open and
  half of it (one semispace) is idle, as with `heap_init`. To grow, open a bigger
  heap and copy.
- **Release is last-in, first-out.** Out-of-order release is refused, not
  deferred. Holes are not supported.
- **A stale handle is caught only while its memory is unmapped.** If the range is
  later mapped again, an old handle points into the new owner's memory and is not
  recognised; a handle is an offset, as in any address-based system.
- **The reservation is part of the loaded image, not a separate `PROT_NONE`
  mapping.** The kernel already accounted for those pages at program start, so
  on a host that enforces strict overcommit the larger image (1.5 GiB of virtual
  memory instead of 1 GiB) is what can fail, and that failure happens before the
  program runs. A refusal from the kernel at `sys_map` time is real code
  (`-errno` is returned unchanged) but is only provoked by the seccomp test on
  Linux; macOS gives no practical way to make `mmap` fail, and the deterministic
  refusals everywhere else are the ceiling and the size checks.
- **The VM is a model, not the OS.** Its window is 8 MiB (the native one is
  512 MiB) and its ceiling defaults to that, so programs that compare VM and
  native set the ceiling first and print offsets relative to the start.
  Host text I/O (`fs_read`, file names, `sha256_region`) on the VM is restricted
  to the program arena and stops with an error otherwise.
- **No performance claim.** Nothing measures allocation speed, mapping cost or
  fragmentation. Stage 0 on the hosted VM went from about 11 s to about 12 s
  because each VM memory access now compares against a limit; that is one
  observation, not a benchmark.
- **Not Go-free end to end.** The first `nexc1` is still produced by the hosted
  Go VM (stage 0); from `nexc1` on, no Go process runs. The full NEX compiler and
  runtime do not use this memory: `nexvm` has its own heap, and compiling
  `core/compiler.nex` natively remains an open gate. `nexc0` itself does not call
  the new intrinsics.
- **macOS raw system calls** (197 for `mmap`) are not a stable public ABI;
  Apple supports `libSystem`.
- **Verification boundary.** Run for this change: macOS arm64 (host), Linux
  AArch64 on a real kernel (Docker: the full `bootstrap_native.py` and
  `heap_check.py`, without the seccomp step, which needs to start containers),
  and the seccomp refusal test from the macOS host through AArch64 Docker. Under
  `qemu-user` on an x86-64 container (the CI route) the fixed point reproduces
  the same hash as the native Linux run and a mapping probe (map, round, release,
  exhaust, zero reuse, trap) passes; the complete `bootstrap_native.py` did not
  finish there because its pre-existing heap tests exceeded their 120 s limit
  under double emulation, so the full suite on that route is not verified here.
