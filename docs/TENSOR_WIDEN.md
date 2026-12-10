# Exact checkpoint widening in the runtime

Two optional builtins: tensor_widen(bytes,offset,dtype,count) and
tensor_ohwi(bytes,offset,ci,co). Both validate the entire byte span, integer
dimensions and a 1,048,576-element cap before allocating the result. The
second is a direct F32 OIHW-to-OHWI conversion for 3x3 convolution. Native
NEX-0 constructs the binary64 exponent and significand exactly for normal
inputs, and scales integer significands by an exact power of two for
subnormals. All nonzero source subnormals fit normally in binary64. Signed
zero is canonicalized; infinities and NaNs are rejected. This does not
change the public Safetensors numerical contract or supported dtypes.
The native VM reloads the byte-string root after output allocation; no
allocation occurs while using raw addresses. The host compatibility path
does not copy the source string into a second full byte buffer.

The library retains nw_decode_bytes_reference and ta_decode_ohwi_reference.
Public checkpoint header validation remains unchanged. The whole-file,
range, cache and convolution paths dispatch to the optional builtins when
present, retaining scalar fallbacks for older runtimes. No new runtime is
needed to read existing checkpoints. The Go unit tests exhaust all 65,536
bit patterns of F16 and BF16 independently and sample 100,000 F32 bit
patterns. The full-language fixture covers every finite exponent, both
signs, fraction edges, random bits, unaligned byte offsets, exact layout
conversion, and refusal of malformed/nonfinite spans on three paths.
No measured performance improvement is claimed until the real-weight gate
runs. This is CPU native widening, not a GPU backend.
