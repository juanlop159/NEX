# Typed SSA for NEX bytecode

`lib/ssa.nex` rewrites bytecode through static single assignment. It is written in typed NEX, reads and writes the bytecode JSON with `lib/bytecode.nex`, and is not part of the default compile path.

```
ssa_build(f)      bytecode of one function  -> SSA with phi nodes
ssa_verify(ir)    structural checks, dominance of every use
ssa_optimize(ir)  folding, branch folding, CSE, phi simplification, dead values
ssa_lower(ir)     SSA -> bytecode, with slot reuse and stack scheduling
ssa_function(f)   all of the above; keeps the original if the result is not shorter
```

Run it on a program: `nex build prog.nex -o in.json`, then `nex run tests/ssa/optimize.nex` in that directory writes `out.json`, executable with `nex exec out.json`.

## Design

- **Variables.** The operand stack and the local slots both become SSA variables. Phi nodes are placed on iterated dominance frontiers, then pruned.
- **Types.** Every value has a static type: `num`, `str` or `any`, found by propagation from constants, comparisons, builtins with a fixed result kind, and phis. Types decide what is safe: an operation whose operands are both `num` cannot stop the program, so it may be deleted or moved; a call, an index, a store, or arithmetic on `any` values keeps its place in the order of effects, because the bytecode can trap on mixed `i64` and `num` and on out-of-range indexes.
- **Passes.** Constant folding (only finite, non-negative-zero results, so the folded constant is the value the VM computes); equality of different kinds; exact identities for `num` operands (`x*1`, `x-0`, `x/1`); a jump on a constant becomes a jump; a jump on `not x` tests `x`; unreachable blocks and their edges disappear; same-block common subexpressions; trivial phis; values nothing needs.
- **Lowering.** Values live in slots chosen by linear scan over live ranges (liveness across blocks, so loop-carried values keep their slot); a value used once is computed at its use when no effect can be reordered; a value that feeds a phi is computed straight into the phi's slot when the phi is dead from there; conditional jumps copy the phi operands of both edges first, which needs no stub blocks because a phi slot is never shared with a value live out of the block.

## What was checked

`python3 tests/ssa_conformance.py` runs:

1. `bc_dump(bc_load(x))` equals `x` byte for byte for the compiler's own bytecode.
2. SSA of every function of the compiler (85 functions, 1559 blocks, 676 phis, 5890 values) verifies, including dominance of every use, recomputed from scratch.
3. Every program of `tests/` and `examples/` that the compiler accepts is compiled, optimized, and both versions run; exit status, output, errors and written files are identical.
4. 60 random programs with loops, branches, `&&`, `||`, repeated and constant expressions, and deliberate run-time traps behave identically.
5. Four fixed programs that once hung or broke the optimizer (`tests/ssa/programs`, found by an independent review) behave identically.
6. The optimized compiler, run on `nexvm`, compiles the compiler to the same bytecode as the original.

## Measured, and not claimed

- Instructions in the 40 corpus programs: 32 934 → 32 498 (−1.3 %). The compiler's own bytecode: 10 915 → 10 867 (−0.4 %).
- Execution time of the corpus: 24.0 s before, 23.8 s after, within noise. **No speedup was measured.** Most of the saving is the unreachable `Num 0; Ret` the compiler appends to every function. Bytecode written by the compiler is already close to what a stack machine needs, and lowering SSA back to it costs copies where a value crosses blocks.
- Without the profitability check the lowered code was 13–30 % *longer* than the input (copies at joins and `&&`/`||`); the check is what keeps the pass from making code worse.

## Limits

- Not enabled by default: nothing calls it from `nex run` or `nex build`.
- Types come from the bytecode alone: values arriving from calls to user functions, indexes and parameters are `any`. The compile-time types of [TYPES.md](TYPES.md) are erased before the bytecode exists and are not yet passed down.
- CSE is within a block; there is no inlining, loop-invariant motion or strength reduction.
- Phi copies are the main remaining cost; a stack-carried phi (`&&`, `||`) is kept in a slot rather than on the stack.
