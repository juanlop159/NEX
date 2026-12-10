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
