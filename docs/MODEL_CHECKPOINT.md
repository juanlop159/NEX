# Model checkpoint and spatio-temporal reference layer

Experimental additions to IMAGE. No production model, no frontier quality claim, no GPU backend. Implementations are NEX source and rely on existing byte-string, array and math VM primitives.

## Checkpoint reader

`lib/weights.nex` implements a deliberately narrow, fail-closed subset of the [safetensors format](https://github.com/huggingface/safetensors#format). It accepts F32, F16, BF16 tensors and widens finite numeric values into existing f64 arrays. A bounded header parser checks exact field names, syntax, duplicate keys, dimensions, byte counts, range bounds, and full contiguous payload coverage. Fields and tensors may appear out of order. The optional metadata object must map strings to strings.

Limitations: whole-file byte string (16 MiB cap **after reading**; callers must bound untrusted I/O separately), 64 KiB header, 1024 top-level entries, rank at most 8, 1,048,576 elements per tensor, printable unescaped ASCII strings only, no zero-sized tensors, no other dtypes, no mmap or quantisation. Nonfinite values are rejected when decoded, not during index-only validation. Negative zero is not a guaranteed preserved bit pattern. This is not a security audit or a complete implementation of safetensors.

`nw_index(data)` returns a validated data base and tensor descriptors. `nw_load(data,name)` revalidates the original bytes and returns [shape, values] for one tensor. The bounded quadratic interval check avoids relying on header ordering; this will be replaced by sorted ranges for large models.

Tests use Python standard-library struct and JSON to produce actual binary fixtures, including subnormal half/bfloat values and malformed files. Both NEX execution paths must accept the valid file, reject 14 malformed headers/payloads and reject 2 nonfinite tensor loads with the expected diagnostic. Python is test-only.

## Shared image and video model math

`lib/video_model.nex`: nonoverlapping cuboid patchification/unpatchification over [T,H,W,C], including single-frame images; linear flow path with t=0 noise and t=1 data; Euler predictor and Heun corrector. The corrector requires a second model evaluation at the Euler proposal. No trained velocity model, no temporal decoder, no generated-video claim.

## Transformer block

`lib/transformer.nex` adds stable SiLU, affine projection, RMSNorm, adjacent-pair RoPE, packed multihead cross-attention, SwiGLU and a pre-normalised residual self-attention block. All operations are f64 reference math. The checkpoint integration test writes 16 F16 tensors as a binary safetensors fixture, loads them in NEX and compares eight final activations against an independently implemented Python block on both execution paths. No claim of trained image-generation quality: these are deterministic artificial weights. No compatibility claim with a named DiT architecture. Positional convention is explicit and unmasked attention is intentional.

## Next gates

- Replace the bounded whole-file reference reader with OS-backed byte ranges and typed tensor storage; differential tests against the upstream safetensors implementation and fuzzing.
- Implement a model-specific transformer block, tokenizer, text encoder and latent decoder against frozen open-weight fixtures. Establish model licensing and reproducible evaluation before selecting a distribution.
- Implement spatial/temporal attention and tiled GPU kernels; validate numerical equivalence to the f64 oracle and measure peak unified memory and throughput on Apple Silicon.
- Evaluate actual images and videos: text alignment, OCR exactness, reference identity, temporal consistency, motion and artifact rates. Compare fixed prompts, seeds, resolution and runtime with open baselines. Frontier claims require measured outcomes.

## Header-only chunk planning

The legacy whole-file API keeps its original limits. The new `nw_header_size`
reads exactly eight prefix bytes; `nw_header_index(header,file_size)` accepts
the exact prefix plus complete header and validates contiguous descriptors
against the declared total size (up to 256 GiB). It uses the same strict
grammar, 64 KiB header and rank/entry limits. Large tensor shapes are
permitted in the header-only path; integer calculations stay exact within
the file cap. `nw_plan_chunk` returns the absolute byte offset and count,
dtype and full shape for a named tensor and contiguous element range.
`nw_decode_chunk` revalidates the header, requires exact range length, rejects
nonfinite data and widens at most 1,048,576 elements. This is a flat chunk,
not a multidimensional slice or a complete resident tensor.

The header, actual size and requested bytes must come from one immutable
checkpoint, with provenance verified externally. The API cannot authenticate
that an arbitrary same-length byte string came from the requested offset.
The native nexrange executable can extract the planned byte range; no
automatic full-language file I/O or mmap bridge is implemented yet.

The hermetic test uses metadata for a logical F32 tensor exceeding 4 GiB
followed by a BF16 tensor, without allocating the declared large payload.
It checks exact offset arithmetic, finite subnormal BF16 decoding, bounds,
shape-product caps, holes, overlaps, and nonfinite or truncated chunks on
all execution paths. Historical tolerances and goldens are unchanged.
