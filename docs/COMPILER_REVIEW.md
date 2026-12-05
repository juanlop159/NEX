# Compiler architecture and review standard

## Separation of layers

| Layer | Responsibility | Current implementation |
|---|---|---|
| Lexical analysis | Byte spans, token kinds, source locations | core/compiler.nex, core/native_lexer.nex |
| Syntax and names | Grammar, precedence, scope, symbol resolution | core/compiler.nex, core/native_parser.nex |
| Representation | Explicit operands, types, and control structure | NEXBC1, native postfix IR |
| Verification | Stack effects, initialization, types, branch structure | core/native_flow.nex, core/native_expr_emit.nex |
| Lowering | Map validated operations to AArch64 | core/native_emit.nex, core/native_expr_emit.nex |
| Image layout | ELF/Mach-O headers and signatures | core/native_image_format.nex, core/native_expr_elf.nex, core/native_signature.nex |
| Host and tools | Bootstrap VM, lab, distribution | cmd/nex/ |

The standalone native parser is a bounded recursive-descent parser with
precedence levels, not the full hosted grammar. Its IR and validation are
not yet a general SSA optimizer. Keep parsing, verification, lowering and
serialization separate; avoid duplicating semantics without conformance
tests between paths.

## Required review questions

- Does a new grammar rule specify accepted and rejected inputs, precedence,
  associativity, scope and diagnostics?
- Does each IR opcode specify width, stack effect, operand types and valid
  successors? Are malformed/truncated streams rejected independently of
  the parser?
- Are all index, size and arithmetic calculations checked before use?
  Are ownership, borrowing, aliasing and cleanup rules documented?
- Does lowering preserve evaluation order, overflow, division and rounding
  semantics? Are ABI registers, stack alignment, branch targets and
  executable permissions correct?
- Is each optimization guarded by a stated equivalence condition?
  Does it fall back when the condition cannot be established?
- Are tests independent of the code under test? Include boundary cases,
  fixed-seed generated cases, differential execution, and platform-specific
  failures. Test actual binary output when possible.
- Does the README reflect the released version versus main? Are claims
  reproducible? Are licensing, provenance and security implications clear?

## Evidence and review status

A passing CI run establishes only the checked cases on those runners.
A review by the same assistant that authored code is a self-review; it
must not be labelled independent. Record the exact commit reviewed,
findings, changes, test results and pending human approval in the PR.
For high-risk components seek an independent human reviewer; a missing
review is a release risk, not a green check. This policy is a documented
process, not a claim that GitHub branch protection currently enforces it.

Suggested background reading: *Engineering a Compiler* (Cooper and
Torczon), *Compilers: Principles, Techniques, and Tools* (Aho, Lam, Sethi,
Ullman), and the Arm A64 instruction set and AAPCS64 documentation.
Use the applicable architecture specification when checking encodings
and ABI details. These are reading references, not a certification of NEX
or a claim that the project implements every technique in those books.
