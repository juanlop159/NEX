# Native lexer bootstrap experiment

`core/native_lexer.nex` ports the byte classification and scanning part of
`lex_nex` to the native subset. A caller fills a `bytes` buffer and passes a
three-element list initialized to [0, 1, 0]. Each `lex_next(src, state)`
updates the next offset, current line and token start. The half-open range
[start, next offset) identifies a token without allocating its spelling.
The return kinds match the hosted lexer: punctuation 0, identifier 1,
number 2, string literal 3, EOF 4. The function skips comments and whitespace.
An unterminated string returns −1 with the opening quote's offset and cursor
at EOF. An invalid input offset or line returns −2. List length and source
bounds use the ordinary checked native access rules.

`python3 tests/native_lexer.py` runs the hosted scanner, checks it against a
Python byte-regex oracle, then builds a signed Mach-O and ARM64 ELF. The
executable checks all expected kinds, byte offsets and line numbers before
timing repeated scans. On macOS it runs directly; on Linux the test invokes
qemu-aarch64. The driver embeds its source. The scanner reads a bounded
in-memory buffer and handles raw spelling, leaving string unescaping and
numeric conversion to the parser.

The compiler builds this scanner via the hosted frontend. A standalone
compiler still needs larger source storage, OS-specific input, a native
parser, analysis and emission, followed by a native-to-native fixed point.
The first independent step is to feed the scanner a file spanning multiple
buffer regions while preserving token offsets and handling a split token.
