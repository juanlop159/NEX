# Native ARM64 binary64 tensor microkernel (experimental)

The NEX-0 seed compiler now emits a native-only f_axpy2(m,dst,src,scalar_bits)
intrinsic. It loads two binary64 lanes from each checked arena span,
duplicates the scalar into a vector register, performs separate FMUL and
FADD operations and writes the two lanes to dst. It checks both spans before
loading, using an unsigned bound that leaves the last eight reserved bytes
untouched. The sources are snapshotted before writing, including overlaps.
No fused multiply-add or reassociated reduction is used.

The opcodes were independently assembled for AArch64 with clang and
disassembled with llvm-objdump. That verifies the encodings, not the runtime.
Native bootstrap tests execute the microkernel, check sentinel words,
overlapping spans, subnormal arithmetic and a rounding-sensitive non-FMA
case, and require four out-of-bounds traps. The hosted stage-0 interpreter
does not expose this native-only intrinsic.

The full-language tensor_gemm(a,b,m,k,n) builtin provides a bounded row-major
matrix multiplication: inputs and output at most 1,048,576 elements each,
at most 50,000,000 scalar products, inputs abs <= 1e100. Native nexvm
allocates output once, reloads input stack roots after possible moving GC,
then uses f_axpy2 across independent output columns and scalar tail handling.
There are no allocations while raw array addresses are held. Output is
a fresh GC-owned numeric array. The existing Go host implements scalar
compatibility with separate multiplication and addition. The reference
interpreter delegates to that same primitive. The builtin is not enabled in
pure challenges; the opt-in nt_matmul_fast wrapper uses dynamic primitive
dispatch and falls back to the original nt_matmul on older runtimes.

The hermetic gate compares 840 dyadic outputs over 105 shapes (even and
odd widths) against both the existing scalar kernel and independent Python
Fraction arithmetic, tests non-contraction and six invalid inputs. The
scalar nt_matmul, existing model paths and previous goldens remain unchanged.
No claim of SIMD speedup or model throughput until actual measurements.
This is CPU Advanced SIMD, not a Metal or AMX backend.

## Ordered convolution microkernel

The native f_dot2 intrinsic multiplies two pairs of binary64 values in a
SIMD register and adds the resulting lanes to the scalar accumulator in
strict ascending order. Both spans are checked before loading. Separate
FMUL and FADD instructions preserve the scalar rounding contract; it never
uses FADDP or FMA. The independent assembler also verified these opcodes.
The bootstrap gate adds two bounds traps, a contraction-sensitive dot and
an order-sensitive cancellation case.

The full-language tensor_conv3 builtin implements checked HWC/OHWI stride-one
3x3 cross-correlation with zero padding and odd-channel tails, reloading
roots after output allocation and never allocating during the kernel. It
keeps the same shape/work and finite input caps as the reference. The Go
compatibility path uses separate scalar multiply/add. TAESD dispatches to
this builtin if available, otherwise to the unchanged ta_conv3. The new
hermetic gate covers 135 shapes, 1,080 exact outputs, five refusals and
rounding-sensitive arithmetic. Real-weight tests retain the same oracle
and tolerances; performance of the new path has not yet been measured.
