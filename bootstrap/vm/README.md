# nexvm — the NEX virtual machine, without Go

`nexvm` is the NEX bytecode VM written in NEX-0 and compiled natively by the
self-hosted seed compiler (`nexc0`). With `cmd/nex/core.json` — the NEX
compiler, which is itself NEX bytecode — it compiles and runs complete NEX
programs with no Go host in the loop:

```sh
sh bootstrap/bootstrap.sh macos /tmp/nex-boot                  # once: builds nexc
/tmp/nex-boot/nexc3 macos nexvm bootstrap/vm/main.nex          # 15 ms, no Go
./nexvm run cmd/nex/core.json examples/forge.nex               # compile + run
./nexvm exec program.nxb                                       # run bytecode
```

The chain is: seed compiler (NEX-0, rebuilds itself) → nexvm (NEX-0) → NEX
compiler (NEX bytecode) → your program. Go is still used once, as stage 0 of
the seed bootstrap, and `core.json` is still produced by the Go host's
`self-build`; regenerating it under nexvm is the next gate.

## What it implements

- All 26 opcodes with the Go host's semantics and messages: binary64
  numbers, checked i64 (overflow and division errors, no silent wrap),
  strings, lists with identity, float arrays, call depth 512.
- The bytecode verifier (the host's `check` and `verifyStack`): opcode
  range, slots, jump targets, arities, and a consistent operand height on
  every path. A malformed program is rejected before it runs.
- Values are NaN-boxed 64-bit words; the heap is a precise copying collector
  whose soft limit and exhaustion policy use the homeostatic rules of
  `bootstrap/heap.nex`. Running out of memory ends with `nex: out of memory`.
- Exact decimal conversion: shortest round-trip printing (Burger–Dybvig with
  big naturals, ties to even, laid out like Go's `%v`) and correctly rounded
  parsing including subnormals.
- `sin`, `cos`, `exp`, `log` with one fixed semantics: Go's results on ARM64
  (the assembly `exp` and the multiply-adds the Go ARM64 compiler fuses,
  verified by disassembly). The Go host itself returns different last bits
  on x86-64; nexvm returns the same bits everywhere.
- Builtins: array len sqrt sin cos exp log abs floor min max print assert
  seconds arg list push pop put slice concat text parse_number unquote read
  resolve absolute is_absolute error arity primitive write_text is_number
  i64 f64 is_i64 ppm png wav.

## Evidence (`tests/nexvm_native.py`, macOS and Linux ARM64; CI adds x86-64 via QEMU)

- 44 of 44 programs in `tests/` and `examples/` give the Go host's exit
  status, stderr, stdout and files (WAV and PPM byte for byte, PNG by
  decoded pixels; elapsed-time lines masked).
- 12 104 `sin/cos/exp/log` results bit-identical to the Go ARM64 host,
  including Payne–Hanek reduction, subnormals and overflow edges.
- 6 021 shortest formats and 3 021 parses match Python's independent
  implementation.
- 53 failing programs produce the host's exact message and status.
- 27 malformed bytecode files are rejected at load; none executes.
- Platform-independent goldens: the same output hashes on macOS and Linux.

## Limits

- Speed: about 3.5–4× slower than the Go VM on the repository's heavier
  programs (10× on one string-heavy case). The seed compiler does no
  register allocation and the interpreter is unoptimised; this is a
  correctness milestone, not a performance one.
- PNG files hold identical pixels in stored deflate blocks; their bytes
  differ from Go's compressed output. Images and audio are limited to the
  16 MB file buffer.
- `absolute` uses the physical working directory; Go prefers `$PWD`, so the
  two differ under a symlinked directory. `parse_number` and `arg` accept
  decimal syntax only (Go also accepts hexadecimal floats and `inf`/`nan`,
  which it then rejects or returns). `seconds` reads the ARM generic timer.
- Not ported: the REPL and lab, updater, `movie`, `explain`, the reference
  interpreter path (`interpret`), and `self-build`.
- Files are written with mode 0755 (the Go host uses 0644).
