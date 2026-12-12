# Full-language range-backed checkpoint I/O (experimental)

NEX adds two impure builtins:

- file_size(path): exact byte size as a binary64 integer, limited to 256 GiB.
- read_range(path, offset, count): returns exactly count bytes, at most 8 MiB,
  with a 64-bit offset. Negative, fractional, nonfinite and out-of-cap
  arguments are rejected. Zero count at EOF is valid. Read beyond EOF fails.

Native nexvm uses sys_open, sys_seek, sys_read and sys_close, with its
existing fixed file scratch region and a GC-owned result string. The Go host
has a compatibility implementation using os.File.Seek and io.ReadFull.
The existing self-hosted compiler obtains builtin arities dynamically and
treats new builtin results as any; no compiler bytecode seed regeneration is
needed for this addition. Both names are excluded from the pure builtin
allowlist. The native code does not call Go or Python.

lib/range_weights.nex provides nrw_open and nrw_load, validating a bounded
Safetensors header and retrieving just a named contiguous chunk. It checks
file size again after reads. No open descriptors are exposed. Files must be
local seekable, regular, immutable checkpoints: repeated opens and size
checks cannot authenticate same-size changes or guard against malicious
concurrent replacement. No model mmap, caching, GPU transfer or persistent
file identity is claimed.

The test builds a sparse >4 GiB checkpoint and reads an actual named
BF16 range directly through run, interpret and native nexvm. Ten failure
paths check EOF, invalid offsets/counts, absent files and corrupt headers.
The existing legacy read() behavior and bytecode goldens remain intact.
