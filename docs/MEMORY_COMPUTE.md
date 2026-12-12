# Memory-sensitive compute reference

This layer is written in NEX and deliberately preserves the existing tensor and transformer implementations. It introduces independent algorithms, not a device backend. The reference remains bounded to one million numeric elements per array and 50 million scalar work units per operation.

## Online block softmax

`nm_attention(q,k,v,lo,hi,nq,nk,d,dv,block_size)` evaluates rectangular attention with half-open visibility intervals per query. Empty rows return zero. For each block compute local scores and their maximum, merge into the global running maximum m, rescale the previous denominator and vector numerator by exp(old_m - m), then accumulate the new exponentials. Divide once per output row.

The auxiliary score/accumulator storage is block_size + dv numeric cells, independent of the number of keys (excluding input, output and interval arrays). Arithmetic remains O(visible_pairs * (d + dv)); no speedup or FlashAttention GPU compatibility is claimed. Intervals can express causal or local windows but not arbitrary disjoint masks. The existing dense shifted-softmax implementation provides an independent comparison. The scalar reference is useful before tiling on Metal.

## Groupwise Q4

`nm_q4_pack(w,di,dout,g)` quantises row-major [input,output] weights in per-column groups along the input dimension. Scale is max absolute weight / 7, zero for all-zero groups. Quantisation rounds to nearest with ties toward positive infinity, clamps to [-7,7] and stores code q+7. Twelve codes fit in an exactly represented 48-bit integer stored as one binary64 numeric cell. Code 15 is forbidden, unused nibbles are zero, and zero-scale groups must use code 7 for each actual element. Groups can be partial; group size is bounded to 256.

`nm_q4_gemm(x,b,rows)` multiplies without allocating a dense dequantised matrix. It decodes codes during accumulation, applies the scale after each group dot product, and returns f64 outputs. `nm_q4_unpack` is a separate debugging path, and `nm_q4_payload` reports only the logical eight-byte numeric payload size (not measured RSS). Group scales and padding must be included in the count. For an aligned group of 48 weights, four packed cells and one scale cell occupy 40 bytes versus 384 bytes of dense f64 payload, a 9.6x reduction; relative to dense FP16 storage, 2.4x. This is a prototype-specific layout, not GGUF/GGML interoperability or a general compression ratio. Small groups and tails reduce efficiency.

Nonzero stored scales must be normal binary64 values (at least 2^-1022); all-zero groups retain canonical scale zero. A nonzero group with a scale that rounds to zero or a subnormal is rejected with `Q4: nonzero group requires a normal scale`. Validation also refuses externally supplied subnormal scales. This avoids silent saturation such as 10*2^-1074 reconstructing as 7*2^-1074. Subnormal weights in a group with a normal scale are permitted; ordinary rounding may map them to zero. Callers must use a dense fallback for rejected groups. The packed format and normal-scale outputs are unchanged. The half-scale bound describes ideal real arithmetic, not an absolute binary64 guarantee for all inputs; finite precision adds rounding error, including in reconstruction and GEMM. No flush-to-zero is assumed. no guarantee of model quality follows. Q4 is experimental, not selected automatically. Inference precision and quality must be evaluated using real model checkpoints.

## Verification

The NEX test compares block sizes 1, 2 and 8 to the existing softmax, tests an empty window and extreme logits, compares the fused product to dense unpacked GEMM, verifies a group-specific error bound, and checks logical payload accounting. A separate Python oracle computes masked attention and the quantised product from definitions, without the NEX packing code; it also checks ten malformed-input refusals (including four exact-diagnostic subnormal scale cases and exact boundary controls) on both VM paths. Python is test-only. CI results must be checked before merge.

## Limits and next work

No OS-backed storage is introduced here. Existing NEX-0 OS heap support is not a full-language tensor ABI; bridging those layers requires explicit lifetime rules, byte ranges, native floating-point instructions and device buffer management. This change establishes scalar numerical contracts for that work. No model weights or GPU runtime are bundled.
