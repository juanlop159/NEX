# Native expression frontend — stage 1

The parser in `core/native_parser.nex` runs in the native subset, consumes
a byte buffer using the native lexer, and writes an exact postfix byte
stream into a caller-provided byte buffer. It never calls the hosted
expression parser. The current hosted compiler is still needed to compile
this parser itself.

Supported grammar (deliberately smaller than NEX):

- Exact decimal integer conversions `i64(42)`, `i64(-42)`,
  `i64("9223372036854775807")`, and `i64("-9223372036854775808")`.
  Unquoted magnitudes are restricted to 2^53-1; decimal strings cover i64.
  Float syntax, escapes within numeric strings, and arbitrary calls are
  not supported in this stage.
- Parentheses, unary minus, multiplication/division/remainder, addition
  and subtraction, with ordinary precedence and left associativity.
- Whitespace and comments through the native lexer.

Encoding: byte 0 followed by eight little-endian two's-complement bytes
for a literal; opcodes 4–9 for ADD, SUB, MUL, DIV, MOD, NEG, respectively.
The result is a byte count on success. Errors: -1 lexical, -2 syntax or
unsupported syntax, -3 literal range, -4 output capacity, -5 nesting
limit (32 parentheses levels). The caller must discard partial output
on error. Input and output must be distinct buffers. The parser does
not yet evaluate operations, enforce runtime arithmetic checks or emit
machine code. No constant folding, symbols, statements or modules.

`python3 tests/native_parser.py` generates an independent postfix
reference from Python's AST and exact integer packing, then builds
actual signed Mach-O and ELF images that compare every byte of the
native parser output. The test also checks malformed expressions,
range limits, nesting and insufficient output capacity. Python is a
test oracle only; it is not invoked by the generated parser.

Next: lower this representation into native instructions, then add
declarations, symbols, typed expressions and statements. File I/O and
general allocation are still required for a standalone compiler.
