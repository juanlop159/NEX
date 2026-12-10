# Google BERT-Tiny adapter (experimental)

The selected checkpoint is google/bert_uncased_L-2_H-128_A-2, declared
Apache-2.0, pinned revision 30b0a37ccaaa32f332884b96992754e246e48c5f.
Official metadata and weights:
https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f
The original model.safetensors SHA-256 is
7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414.
Weights are not redistributed in NEX. Download and verification will
be performed by the independent real-weight harness.

The adapter implements the documented 2-layer, 128-hidden, 2-head,
512-intermediate BERT encoder with learned 30522-token, 512-position
and two-segment embeddings, bidirectional attention, post-residual
LayerNorm (epsilon 1e-12), and GELU x*Phi(x). It transposes original
[out,in] dense weights to the existing NEX [in,out] representation.
It retrieves only requested embedding rows. It accepts explicit IDs
and segment IDs, unpadded sequences of 1..64 tokens; no pooler,
MLM logits, training or padding mask. It permits either bare or bert.
parameter prefixes, and legacy gamma/beta LayerNorm names with
ambiguity rejected. The actual checkpoint key layout and supported
dtype set still need confirmation by loading the pinned file in CI.

The GELU implementation evaluates a convergent series/continued
fraction for the regularised incomplete gamma at shape 1/2. In an
independent Python formula experiment, 76,001 points over [-38,38]
matched math.erfc to max absolute error 6.661338147750939e-16.
The mandatory NEX fixture compares 401 values on all three execution
paths. This is not a claim that the BERT checkpoint inference passed.
BERT is an English pretrained text encoder, not an image generator
or a replacement for the text encoder of a released diffusion model.
