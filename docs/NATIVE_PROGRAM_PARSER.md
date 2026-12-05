# Native straight-line program frontend — candidate

The native compiler accepts either an arithmetic expression or a complete
`fn main()[:i64] { ... return expression; }` unit. Inside main, at most eight
local i64 variables may be declared with let and updated with assignment.
Names resolve by exact byte spans into the source. A declaration becomes
visible only after its initializer. Duplicate declarations, unknown names,
invalid entry signatures, missing delimiters and trailing tokens are rejected.

IR adds GET (2) and SET (3), each followed by a single slot byte. The
emitter validates definite assignment, contiguous slot creation, stack
balance and slot limits before lowering. Locals are separate from operands
in the stack frame; assignment preserves ordinary checked arithmetic.

The lexer now accepts an explicit source length; unused buffer capacity
is never interpreted as source. Existing full-buffer scanner API remains
compatible. The standalone Linux driver passes the exact number of bytes read.

Tests compare native parser bytes to independent reference sequences,
check malformed and truncated input, and compare complete ELF output
from the standalone driver against the hosted backend for representative
programs. Bounds: 256 input bytes in the driver, 256 IR bytes, 504 output
bytes, 8 locals, 32 expression nesting/operand depth. No branches,
multiple functions, general types, imports, heap or complete bootstrap.
