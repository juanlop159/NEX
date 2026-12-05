# Native multi-function frontend — stage 2 candidate

The first pass records declarations before any body is parsed. The second
pass binds each function's i64 parameters as initialized local slots,
parses statements and a final return expression, and resolves calls by
name span and arity against the complete directory. Functions may appear
after their callers, including mutual references. A local shadows a
function of the same name; calls to the entry main are rejected.

The existing single-function parser does not enable calls. Multi-function
IR adds an unresolved six-byte CALL (47, two u16 source offsets, arity).
Resolution rewrites it to opcode 48, a one-byte directory index, three
reserved zero bytes, and arity. This preserves all instruction offsets.
Each four-byte IR index record stores the start and exclusive end of a
function's IR. A successful result is the function count. All output
buffers must be distinct and discarded on failure.

Limits inherited from the directory and body parser: 32 functions in the current candidate,
eight simultaneously live local/parameter slots per function, eight arguments, 32
expression nesting levels, eight nested structured blocks. The frontend resolves CALL but leaves execution to the separate ARM64
backend. Native compiler fixed-point self-build remains open.

Tests compare complete resolved IR and function index bytes to independent
literal/get/call constructions. Cases include forward calls, mutual
references, nested arguments, arity errors, missing functions, shadowing
and malformed bodies. Parser tests execute on native ARM64. The separate emitter suite executes
programs generated from the resolved IR on Linux ARM64.

## Nested return candidate

Multi-function bodies may return from within if/else and while blocks.
Opcode 49 consumes a single i64 result and terminates that runtime path.
A final top-level return remains mandatory, even when every branch returns.
The single-function grammar is unchanged. Parser tests cover exact IR
and missing return values. Unreachable code is still parsed and validated.

## Lexical scope candidate

The multi-function grammar accepts scalar `let` inside structured blocks.
Names become visible after their initializer and disappear at block exit;
active-name shadowing is rejected, sibling blocks can reuse a name, and
the eight simultaneously live local/parameter slots remain bounded.
A call used as a statement emits DISCARD (50), consuming its scalar result.
The legacy single-function parser contract remains unchanged.

## Compound conditions candidate

Multi-function if/while conditions additionally admit comparison chains
joined by `&&` or `||`, with AND binding more tightly than OR. Plain
comparisons retain their existing IR. A compound condition materializes
comparison results (51..56), emits AND/OR short-circuit starts (57/58)
and matching joins (59). Arithmetic grouping remains available; general
Boolean expression values, Boolean annotations and logical grouping
parentheses remain outside this bounded grammar.
