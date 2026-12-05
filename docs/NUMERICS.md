# Checked i64 — 0.0.9

The legacy numeric type is binary64 (`f64`). No existing literal semantics or bytecode format was changed. `i64("9007199254740993")` creates a distinct exact signed 64-bit runtime value. `i64(42)` accepts an already represented, integral f64 within ±(2^53−1). A decimal string is required outside that region. Conversion cannot recover precision lost in earlier f64 expressions. `f64(i64(...))` rejects conversions that cannot be represented exactly, rather than silently rounding.

`+`, `-`, `*`, unary `-`, `/`, `%` and comparisons support two i64 operands. Division truncates toward zero, remainder follows the dividend; zero divisors and signed overflow trap. Mixed operands trap, including equality. Comparisons return the legacy 0/1 f64 booleans. `print`, `text`, `is_i64` and heterogeneous lists support exact values. Legacy numeric arrays, conditions and math primitives still require f64. Use `while x < i64(...)` rather than an i64 directly as a condition.

Both VMs use the same underlying checked primitives in the Go host. The checks described here happen at run time. Since the static type system ([TYPES.md](TYPES.md)) the compiler also refuses `num`/`i64` mixing wherever both types are known. Typed IR and native lowering of these operations remain separate gates. No claim of arbitrary-precision integers or full memory safety.

Validation: 24,960 integer operations against Go math/big (add/sub/mul/div/rem, boundary and fixed-seed random inputs); valid source on both VM paths; invalid source cases verify traps; full existing regression suite. See `cmd/nex/integer_test.go` and `tests/i64.nex`.
