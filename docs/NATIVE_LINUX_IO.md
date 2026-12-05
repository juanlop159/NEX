# Linux native expression compiler — standalone candidate

The explicit `core/native_linux.nex` target emits only Linux ARM64 ELF.
It accepts `linux_read(fd,buffer,offset,count)` and `linux_write(...)`,
where the descriptor, offset and count are i64 and buffer is mutable
`bytes`. These calls return the Linux kernel's signed result (negative
errno on failure), without libc. Before entering the kernel, unsigned
bounds checks require offset <= length and count <= length-offset.
Invalid bounds trap. The object and dual-image targets reject these
intrinsics, preventing Linux syscall numbers from entering Mach-O.

`examples/native_expr_cli.nex` is a bounded standalone expression
compiler: read stdin to EOF (maximum 256 bytes), compile, write the ELF
to stdout. It handles short reads/writes and EINTR, and rejects excess
input. It emits no output on a compilation failure. A write failure may
leave a partial file. Process statuses: 0 success, 1 input/size failure,
2 compilation failure, 3 output failure. No diagnostics on stdout.
The output remains bounded to 504 bytes. Source uses the grammar in
NATIVE_PARSER.md, not general NEX programs.

To build, copy core/ and the example to a scratch folder, saving the
example as native-input.nex and changing its import to
`use "core/native_expr_elf.nex";`. Run `nex run /path/to/NEX/core/native_linux.nex`
there. On Linux ARM64, chmod +x native-linux and execute:
```sh
printf 'i64(19)+i64(23)' | ./native-linux > program
chmod +x program
./program
echo $?
```
Expected status 42. On x86-64 Linux use qemu-aarch64 for each execution.
The first build still uses the hosted compiler. The resulting compiler
and generated program run without it. macOS only cross-compiles this
target; Darwin-native I/O must use a separate documented platform ABI.

Tests validate target separation on both hosts; Linux CI executes the
standalone compiler, compares its actual stdout bytes to independently
checked reference ELF images, then runs the emitted file. Also checks
invalid input, capacity, kernel error return and buffer bounds.
This is not a self-hosting compiler fixed point or full language support.

## Large driver diagnostics — candidate

The separate `examples/native_unit_cli.nex` reports failures on stderr.
The stdout stream contains only generated ELF bytes on success. Parser
errors include the zero-based byte offset of the current token and its
one-based line (a nearby location, not a full source-span diagnostic).
Lexical errors, unsupported syntax, integer literal range, capacity and
compiler limits are distinguished. Lowering/image capacity errors do not
claim a source location. Input errors and oversized source retain exit 1,
compilation failure exit 2, output write failure exit 3. Diagnostics use
bounded native formatting and the same checked syscall adapter; no host
runtime is involved after the initial compiler build. A kernel SIGPIPE or
failed stderr descriptor may prevent reporting, and a write failure can
leave partial output. The small driver remains unchanged.
