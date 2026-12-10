# Native bounded range I/O

`bootstrap/range_io.nex` is a standalone native NEX-0 program, built with
the existing self-hosted compiler. After bootstrap, it uses only checked
native syscalls, including the OS-backed arena. No Python or Go process is
needed to execute the resulting binary.

    nexrange FILE OFFSET COUNT

Offsets and counts are unsigned decimal; offset is capped at 256 GiB,
count at 8 MiB. The reader reserves a 64 KiB skip buffer plus the requested
range (rounded up by the existing mapping API). It skips sequentially,
then reads exactly COUNT bytes into the second part of the mapped region.
It retries EINTR, handles short reads and releases the mapping. Premature
EOF or input errors produce no stdout. Zero count is allowed at or before
EOF. A write failure can leave partial output. This is not random access:
without pread/lseek, cost is O(offset + count), and repeated distant ranges
are inefficient. The reader accepts local paths; use only regular,
immutable files in model workflows. It is not a filesystem sandbox or a
checkpoint parser. Concurrent file modification is outside the contract.

Statuses: 0 success, 2 invalid arguments, 3 memory/release refusal,
4 open/read failure, 5 unexpected EOF, 6 output failure.

Native bootstrap conformance compiles this utility and checks 33 ranges
against independent Python byte slicing or SHA-256 (including 8 MiB),
plus 12 invalid/truncated requests with empty stdout. Runs on Apple
Silicon and Linux AArch64 (QEMU on x86-64). No historical goldens changed.

This is groundwork for range-backed checkpoint access. It does not yet
connect to the full-language VM, which still uses whole-file reads.
A random-access syscall and lifetime-safe tensor storage ABI are next;
do not advertise SSD offload, memory mapping of model files, or a
measured throughput improvement from this standalone utility.
