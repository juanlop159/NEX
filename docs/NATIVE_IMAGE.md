# ANVIL candidate — direct executable output

The new NEX program `core/native_image.nex` generates two complete
executable images from the checked native integer subset. Internal
function calls have already been resolved by the native backend.

- Linux ARM64: ELF64 executable, a read/execute load segment and a
  non-executable stack. An entry stub calls main and invokes Linux exit.
  No dynamic loader or libraries.
- macOS ARM64: Mach-O executable, a page-zero guard, read/execute text
  and read-only link-edit metadata, 16 KiB alignment, LC_MAIN, dyld and
  libSystem. The system supplies process entry and return. Apple's
  codesign tool must apply an ad-hoc signature before execution.
  The NEX compiler does not yet implement code signing.

Both images share exactly the same program instruction bytes as
`native.o`; only their packaging and Linux entry stub differ. No
assembler, C compiler or static linker is invoked in this path.

## Try on macOS

From a separate, empty directory:

```sh
cp /path/to/nex-lang/examples/native_calls.nex native-input.nex
nex run /path/to/nex-lang/core/native_image.nex
chmod +x native-macos
codesign --force --sign - native-macos
codesign --verify --strict native-macos
./native-macos
echo $?
```

Expected status: 144. This does not bypass platform security. The
signature is local, not notarization or publisher authentication.

## Validation

The Python test independently parses both headers, segments, entry
offsets and byte payloads. It compares two builds and checks execution:
QEMU user-mode on Linux x86-64, real Apple Silicon on macOS CI.
Neither QEMU nor Python is needed to produce the images. Direct images
are capped at 32,768 instructions pending a more efficient byte writer.
The entry point is still restricted to main returning i64, reported by
the OS as an 8-bit process status. No external symbol imports, native
arrays, native heap or standalone compiler are claimed.

Format references: Arm AAELF64 specification, Linux elf(5), Apple Mach-O
loader definitions and platform codesign conventions.
