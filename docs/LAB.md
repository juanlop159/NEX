# NEX Lab — interactive preview

Launch with `nex repl`. The lab compiles each cell through the NEX-written
frontend and executes its bytecode on the existing VM. It is not a separate
language, a shell, or a native JIT.

```text
nex> let n = i64(7)
nex> n = n * i64(6)
nex> n
42  : i64
nex> fn twice(x) { return x + x; }
defined twice(1 parameters)
nex> twice(i64(21))
42  : i64
nex> :inspect twice(i64(21))
```

Use `:learn` to discover the basics. Expressions show their value and
runtime type; statements end with an optional semicolon at the end of a
cell. Bindings and functions persist in the session. Define one function
per cell; redefinitions replace the previous function. A defined
`fn main()` can be called with `main()`. Multiline cells are recognized
by unmatched delimiters; use `:begin` and `:end` for explicit grouping,
especially if/else across lines. `:cancel` discards unfinished input.

`:inspect EXPR` compiles without executing, reporting actual raw and
optimized bytecode lengths and the optimized instruction listing.
Raw mode still folds constants. This is not a timing measurement.
`:vars`, `:functions`, `:history`, `:undo`, `:reset`, and `:quit`
are available. History is bounded and in memory only.

Each successful cell commits its new memory state. On failure, the
previous bindings and mutable list/array graph are retained, including
aliases; previous cells are never replayed. Undo restores one previous
in-memory state, not external effects such as files and printed output.
A one-million VM-instruction budget limits interactive loops and recursive
work; this is not an OS sandbox, a wall-clock limit or a memory limit.
Run only trusted code. The usual VM semantics apply (including f64 indices
and numeric conditions), not the more restricted native subset.

Current limits: no imports, native JIT, terminal
line editing/history keys, or full debugger. The terminal adapter is in
the existing Go bootstrap; compilation is done by NEX. The long-term goal
is to migrate the adapter along with the native runtime.

## Guided practice

`:learn es` displays examples in Spanish. `:challenge` lists five exercises;
choose `:challenge 1` through `:challenge 5`, solve it in ordinary cells,
and use `:check`. Each check compiles and executes the specified expression
and compares the actual value and type against an expected result. Checks
use independent cloned state and restrict available builtins to computational
operations (no file I/O, printing, or host primitive dispatch). This is not
an OS sandbox. A passing exercise is evidence for those cases, not a proof
for all inputs. Challenge selection is not part of undo; reset clears it.

## Execution evidence

`:trace EXPR` executes the expression on a cloned session using only computational builtins. It counts actual VM bytecode dispatches, calls (including builtins), peak user-function depth, and the peak operand depth observed before an instruction. `:compare EXPR` runs the raw and optimized versions separately from identical cloned state. It checks exact scalar results (including floating-point bit patterns), reports dispatch-count differences and prints the optimized execution trace. Collection equality is explicitly not claimed. Neither command commits mutations to session memory or permits external I/O. Counts exclude compilation, state cloning, and work inside builtins; they are not elapsed-time benchmarks or ARM64 instruction counts. Raw compilation still folds constants.

## Save experiments, inspect memory

`:save PATH` creates a new local NEXLAB1 JSON snapshot of bindings, exact values,
collection references and function definitions. It does not overwrite a file.
`:load PATH` restores a trusted snapshot, validates its graph and compiles
its definitions without executing them. Aliases and cycles survive; integer
values and IEEE 754 bit patterns are preserved. History and challenge progress
are not stored. A load is undoable in memory. The format is limited to 8 MiB
and 100,000 items; do not load untrusted sessions or mistake snapshots for a
sandbox or a permanent cross-version compatibility guarantee. Files may
contain private data. `:memory` displays logical object IDs and their links,
not actual addresses or byte allocation measurements. Large graphs are
truncated for display.
