# Native optimization: literal encoding and tail recursion

This change reduces unnecessary work in the ARM64 backend without changing
the checked integer contract.

- Literal materialization emits one MOVZ followed by MOVK only for nonzero
  remaining halfwords. Zero takes one instruction. Values are kept in exact
  i64 arithmetic during decomposition; both signs and INT64_MIN are covered.
- Explicit negative numeric literals such as i64(-42) are accepted, subject
  to the existing exact numeric-to-i64 conversion limit. Larger integers
  still require decimal strings.
- A direct self-call whose result is immediately returned can reuse the
  current frame. All new arguments are loaded before the parameter slots
  are overwritten. A branch returns to the first body instruction.
  Non-tail calls, mutual recursion, and other functions still use BL and
  normal stack frames. No general recursion-depth protection is claimed.

Tests inspect actual emitted instruction words and compare exact results
with the independent ARM64 simulator. A stack-budget check covers 5,000
tail calls and argument permutation. Apple Silicon smoke tests run one
million iterations. Overflow still traps. This is not a universal speed
claim; fewer instructions and bounded self-tail stack use are structural
properties. The compiler remains hosted and uses the platform linker.
