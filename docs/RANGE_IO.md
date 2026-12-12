# Native bounded random-access range I/O

`bootstrap/range_io.nex` is a standalone native NEX-0 program built by the
existing self-hosted compiler:

    nexrange FILE OFFSET COUNT

The compiler now emits the native `sys_seek(m,fd,offset,whence)` intrinsic:
Linux AArch64 lseek syscall 62 and Darwin ARM64 lseek syscall 199, with
the existing negative-errno convention. Offsets and results are signed
64-bit integers. This is a native-only intrinsic; it is not a full-language
NEX built-in and the hosted stage-0 prelude does not emulate it. The compiler
can still bootstrap because its own file reads do not require seeking.

The utility accepts unsigned decimal offset <= 256 GiB and count <= 8 MiB,
opens a seekable local file, checks its end offset (also for zero-length
requests), seeks directly to the requested location, then reads exactly the
requested bytes. The mapped region is count + 8 bytes rounded by the existing
OS mapping API; the eight spare bytes satisfy the native checked-read
boundary. It retries EINTR on read and does not emit data before a complete
read. Premature EOF and input errors produce empty stdout; output failures
may leave partial bytes. The file must be regular and immutable for model
workflows; concurrent modification is outside the contract. Seek failure is
reported as a read failure. This is neither mmap nor pread: the file offset
is private to each process, and no shared concurrent descriptor is exposed.

Native bootstrap conformance tests 36 valid byte ranges, including an
8 MiB payload and a sparse file beyond 4 GiB, and 13 negative cases with
empty stdout. The fixture does not allocate 4 GiB of RAM or physical disk.
Existing historical VM goldens remain untouched.

This enables random-access extraction in the native utility, not SSD-backed
inference yet. The full-language VM still needs a bounded file-range builtin
and an ownership/validation contract for tensor descriptors. No measured
SSD throughput or peak-memory improvement is claimed by this change.

## End-to-end sparse checkpoint gate

The native bootstrap suite also writes a sparse Safetensors file containing a
logical F32 tensor over 4 GiB followed by four BF16 elements. The compiled
nexrange binary extracts the prefix and exact header, the full-language NEX
planner computes a named chunk's absolute range, nexrange reads that range,
and both hosted and reference NEX execution paths decode the two values
exactly. The Python harness only orchestrates the test and independently
checks the bytes and offsets. It does not participate in the native reader or
the tensor decoder. This is staged integration via files, not automatic
production SSD streaming inside the full-language runtime.

The full-language builtins and direct chunk reader are now implemented in the experimental branch; see [RANGE_WEIGHTS.md](RANGE_WEIGHTS.md). Earlier staged-reader descriptions above describe its standalone mode.
