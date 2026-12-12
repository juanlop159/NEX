# Byte BPE reference

`lib/byte_bpe.nex` is a deliberately bounded, deterministic byte-pair
encoder and decoder. Literal byte IDs are 0..255. Rule r (zero-based)
creates ID 256+r from two previously defined IDs. The flat numeric
merge table has at most 1024 unique pairs. Encoding one input piece
(up to 256 bytes) chooses the smallest present merge rank and replaces
all non-overlapping occurrences left-to-right. Pair comparisons are
capped at 20 million. Decoding expands the acyclic rule DAG using an
explicit stack, caps output at 256 bytes and refuses invalid IDs.

The contract is byte-oriented, not Unicode-normalising or linguistic.
It supports arbitrary bytes including NUL and multibyte UTF-8; the
decoder returns a numeric list of bytes, not an implicitly validated
Unicode string. It has no special token policy, whitespace splitting,
regex pretokenisation, byte-to-Unicode remapping or learned vocabulary
loader. It is not compatible with CLIP, GPT-2, T5 or SentencePiece as
shipped. The fixed fixture's rules are synthetic, not model-trained.

The independent Python test uses a ranked pair dictionary and compares
exact IDs for 48 cases, including overlapping rules, accented text,
emoji, malformed UTF-8, long repeated byte spans and deterministic
random input. Every case requires a byte-exact round trip within NEX.
Five invalid inputs must fail. Both hosted routes and native IMAGE QA
use the same independent oracle. No existing golden is changed.
