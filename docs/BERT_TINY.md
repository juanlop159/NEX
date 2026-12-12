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

## Reproducible real-weight gate

The separate IMAGE pretrained text encoder workflow builds the exact SHA
on Linux and Apple Silicon and downloads the pinned original Safetensors
file only when explicitly requested. It compares all 512 hidden values
per case for two explicit four-token sequences, including different
segment IDs, using PyTorch FP64 as an independent implementation of the
BERT layers and original weight orientation. Both run and interpret must
meet abs_tol=1e-9/rel_tol=1e-8, with per-process timing and RSS recorded.
No native VM performance assertion is made by this hosted gate. The
original checkpoint header was not accessible in the development sandbox
(DNS resolution failure); its actual key/dtype compatibility is part of
this gate rather than a preverified claim.

    sh build.sh
    python3 tests/bert_tiny_check.py --weights /tmp/bert-tiny.safetensors \
      --download --nex bin/nex-darwin-arm64 --report /tmp/bert-tiny.json

The model receives explicit IDs, not tokenized natural language. A verified
WordPiece implementation and a compatible trained generative model remain
separate requirements. PyTorch is used only by the independent test oracle.

## ASCII WordPiece subset

The original tokenizer family differs from byte BPE. lib/wordpiece.nex
indexes a line-based vocabulary with a bounded open-addressed hash table,
ASCII-lowercases, separates ASCII punctuation and whitespace, then performs
greedy longest-match WordPiece with ## continuations. Unmatched words map
entirely to UNK; over-100-character words also map to UNK. CLS and SEP are
added. It explicitly refuses non-ASCII input and sequences exceeding 64
IDs. This is not full BasicTokenizer Unicode cleanup/accent stripping,
CJK segmentation or literal special-token handling. The fixture checks ten
cases with independent regex/greedy reference and four refusals on all
three runtime paths. The dedicated pretrained workflow obtains vocab.txt
from the same immutable model revision, records its observed SHA-256,
checks all 30,522 vocabulary entries and compares token IDs on hosted
paths. nbt_encode_text then compares all 512 hidden outputs for Hello world
against the explicit ID route; that route already has a separate PyTorch
oracle gate. The vocabulary hash is recorded, not independently pinned
before download; model weights still require their published SHA-256.

The 4ab7071e real-weight workflow passed on both Linux and Apple Silicon.
Both observed the identical vocabulary SHA-256
07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3,
which is now an enforced download integrity check. The recorded maximum
absolute hidden-state error across the two cases was 4.22e-15 on Linux
and 4.44e-15 on Darwin. These are hosted run/interpret results, not native
VM certification. The separate language conformance at that SHA failed
in the unrelated synthetic prompt oracle before invoking NEX.
