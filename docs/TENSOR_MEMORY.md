# Tensor memory primitives

Responding to audit 7594547471: the five-frame persistent sequence
was 5.17x slower than dense despite 76.84% fewer convolution positions.
The no-op was roughly 210 ms versus 44 ms dense. The next intervention
moves element-wise comparison and copying out of user-bytecode loops.

tensor_diff(a,b,c) checks equal bounded numeric-array lengths divisible
by c, validates EVERY element of both operands in the historical
abs<=1e100 domain, and returns a 0/1 changed-pixel array. Numeric
equality (including signed zero) matches the existing reference.
Native allocation precedes the scan; roots are reacquired after
possible moving GC. tensor_valid(a) returns 0/1 for the same domain.
tensor_blit(dst,src,di,si,count) is bit-preserving span copy, in scalar
element units, with checked nonnegative exact integer offsets/count,
including zero length at the end and overlapping self-copy. It mutates
the caller's destination; no GC or allocation. It deliberately does
not validate numerical values (copy semantics, not arithmetic).

Native ARM64 and hosted implementation preserve the original array
limit. Tests cover exact diff, validation, both overlap directions,
zero span, source preservation and seven refusals; forced GC checks
relocated source roots. These primitives alone do not constitute a
measured session speedup. The session integration is a separate change.

## Session integration

Numeric-array wrappers retain scalar reference paths. nds_copy and
nds_tile use checked span copies; nds_diff and ndx_mask compare every
channel through the validated native difference primitive before tile
or pixel propagation. nds_dense copies one contiguous row per tile,
with an explicit scalar materialisation control. Packed output validity
uses the same historical abs<=1e100 predicate in the runtime, not a
weakened domain. Pixel updates avoid a redundant initial full packed
allocation and copy selected channel spans to private tile copies.
All prior state is still immutable by caller contract, and both old
and new paths retain their previous numerical and work limits.
Existing independent session tests retain their goldens; additional
assertions compare scalar and accelerated materialisation in each
runtime. A full sequence benchmark and separate phase measurements
are needed to determine whether these changes remove the regression.

## Matched phase benchmark

The existing real-weight full-sequence tests remain unchanged. The
additional cifar_memory_phases test measures the same input and output
shapes (131,072 and 32,768 scalars) using the original CIFAR10 weights.
It compares explicit scalar and runtime policies in six AB/BA pairs
after warmup, for no change and one changed source pixel. Every result
must match: the change mask against the known edit, copy against input,
materialisation against a dense convolution of the cached snapshot.
Separate durations cover validation, diff including its validation,
copy, and full output materialisation. These phases overlap in purpose,
so their medians are not a full update measurement or additive speedup.
The materialisation is of the unchanged session snapshot in both cases.
The full sequence remains the appropriate test of the performance
hypothesis. Archive all phase timings and provenance; no threshold
or speedup claimed before measurement. No changes to numerical goldens.
