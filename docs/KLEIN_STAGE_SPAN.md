# Exact binary64 span decoding for staged Klein inference

Experimental NEX implementation on top of the staged and storage
admission branches. The current scalar reader invokes two four-byte
little-endian loops for each value. The optional span reader assembles
both unsigned words directly inside one bounded loop and retains the
same exponent table, fractional conversion, magnitude cap and sign.

For every byte pattern, word assembly is exact in binary64: each
unsigned word fits in 32 bits, and the assembled mantissa integer
fits in 52 bits. No change to the stage file header, byte order,
precision, tile layout or model arithmetic. The reader continues to
reject nonfinite values and absolute magnitudes above 1e100.
As in the reference NEX contract, the sign of numeric zero is not
guaranteed; nonzero values must preserve their exact bits, including
subnormals. The trusted supervisor still verifies full receipts and
model asset identities. This is not quantization, a GPU backend, or
a claim of speedup before native timings.

## Explicit execution

Use the same preparation and asset verification as KLEIN_STAGED.md.
Select the new reader at the first stage and retain it on every advance:

    python3 -B tools/klein_staged.py advance --out /private/job --nex /approved/nex --weights /approved/weights --qwen-manifest /approved/qwen-manifest.json --vae-source /approved/vae.safetensors --backend 0 --fast-reader --allow-render

Storage admission from #145 is independently optional.
The run record adds reader=span-f64/1 only on the new route; it is
bound into each receipt. Changing reader on an incomplete job is
refused before creating another attempt (after existing runtime/asset
checks). A completed job is idempotent. No automatic migration or
cross-source resume: the source identity is still exact. Without
--fast-reader the original mode and record fields remain unchanged.

The native stage modes 0/1 remain fixture/original with scalar
reading; 2/3 select the matching span reader explicitly. Do not
treat mode 2 as an original pretrained model run.

## Verification

    python3 -B tests/klein_stage_span_formula_check.py
    python3 -B tests/klein_stage_span_check.py /absolute/nex
    python3 -B tests/klein_stage_span_check.py /absolute/nex --route run --full-context

The formula test enumerates all 2048 exponent encodings, both signs
and 16 mantissa patterns per combination, using independent IEEE754
unpacking as the oracle. This test was executed on Linux against the
byte-identical Git blob fe74edd3b0cd0e3f82d7a293327a7a1f854ece40:
65,536 patterns, 43,368 accepted with exact bits and 22,168 refused.
An independent JavaScript DataView oracle returned the same counts.
These are formula checks, not NEX runtime evidence.

The native test compares both readers across exponent strata, tile
sizes, malformed headers and nonfinite/magnitude refusal. Both
readers must produce identical numerical output, preserving all
nonzero binary64 bits. Alternating timing trials use trace-free
checksums to reduce output overhead. The optional full-context
stress tests 3,932,160 synthetic values, not actual Qwen inference.
There is no minimum speedup assertion; timings include startup and
file reads, not a standalone kernel benchmark.

The full fixture tests require the span reader to reproduce the
monolithic PNG and the independent per-step latent oracle. Mocked
host tests exercise both readers, interruption, immutable prefix,
reader mismatch and idempotent completion. Linux and Apple Silicon
CI must pass at the exact candidate SHA. No local native binary is
available and GitHub clone DNS is blocked in the author environment.
No actual modern pretrained rendering, quality or latency claim.
No tolerance, golden, default route or main changes.
