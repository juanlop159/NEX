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

## Real-weight native A/B

The optional `tests/taesd_native_pair.py` harness builds the seed compiler
and native VM from the current checkout, self-compiles one NEX program into
one bytecode file, then runs scalar and SIMD convolution selections inside
that exact VM. Both routes read the same immutable checkpoint by ranges.
Every output must match the pinned PyTorch f64 reference and PNG oracle;
all 192 scalar/SIMD float outputs must also match each other exactly.
It records source, compiler, VM, bytecode and checkpoint hashes, per-child
RSS and wall time. Three alternating pairs follow one warm-up per route.
QEMU results are explicitly labeled emulated/wrapped, not physical ARM64
performance evidence. Use --correctness-only for an initial QEMU check.

```sh
sh build.sh
python3 tests/taesd_native_pair.py --weights /tmp/taesd_decoder.safetensors \
  --report /tmp/nex-taesd-native.json --pairs 3
```

The existing image_qa.py --build-native gate also now runs the raw SIMD
bounds checks and sparse native range reader gate before IMAGE conformance.
No new workflow is automatically triggered solely to benchmark the native
pair; run the harness in an isolated checkout with available compute. The
current CI queue has many unvalidated revisions, so avoid treating queued
or historical successes as validation of this SHA.

## Packed multihead attention

The new tensor_mha(q,k,v,nq,nk,heads,d,dv) builtin operates directly on packed
[token,head,feature] arrays, including rectangular cross-attention and a
value width different from the key width. It avoids the reference's three
head-specific array copies and uses one key-score row (O(nk) scratch), not a
quadratic score matrix. Native scratch uses the existing A_FILE region,
which is exclusive to this synchronous builtin; no I/O or allocation occurs
while raw addresses are in use. Output is a fresh GC array. SIMD dot/axpy
operations retain the reference order and softmax uses the same max-shifted
three passes. The host compatibility implementation uses scalar arithmetic.

The transformer projection now dispatches through nt_matmul_fast, and
nx_mha dispatches to tensor_mha when available. nx_mha_reference remains
unchanged for differential tests. The new gate checks exact equality within
each runtime and 480 activations against independent Python math across 48
shapes, plus extreme logits and five refusals. The existing end-to-end
transformer, conditioning and generative gates remain mandatory. The native
SIMD gate now tests actual minimum-subnormal bit patterns, not just a small
normal number. No GPU or speedup claim is made for this revision.

## Forced collector boundary

The native bootstrap gate includes `bootstrap/tests/tensor_gc.nex`, an
internal VM fixture that lowers the soft allocation threshold to the exact
live byte count immediately before each accelerated builtin's output
allocation. It requires the collector counter to advance and a selected
input address to actually move, then verifies retained roots, unchanged
input values and exact GEMM, convolution and uniform-softmax results. This
is a deterministic moving-GC boundary test, not merely allocation churn or
an assumption that a collection happened. The fixture is also reached from
`image_qa.py --build-native` via check_simd. No production GC policy or
historical golden is changed.

## Native compiler regression repair

Linux CI for caa4303f08501c5ade11e130ee2a1d160993ed20 passed the native
seed fixed point, cross-target determinism, sparse range extraction and
raw SIMD lane/trap checks. It then failed compiling the VM fixture with
`bootstrap/vm/builtins.nex:612: duplicate variable`. NEX-0 uses a function-wide
local namespace, so two separate loops in bi_mha cannot redeclare p or t.
The probability and value-channel locals now have distinct names. No
instruction ordering, arithmetic, memory limit or expected output was
changed. The corrected full native fixture still requires a CI rerun.

## Early compile gate

The conformance workflow now runs tests/native_image_preflight.py directly
after building the hosted executable, before its language regression suite.
Hosted NEX-0 stage 0 compiles the actual native VM and the forced-GC fixture
for the runner's target; the existing independent ELF/Mach-O structural
parser checks the images. This requires no emulator or execution of native
code, catches native-only compiler errors sooner, and does not replace any
later native execution, self-hosting or numerical gate. It adds compile
work to CI rather than disabling or relaxing any existing test.
