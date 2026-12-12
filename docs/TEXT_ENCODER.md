# Reference text conditioning

`lib/text_encoder.nex` connects the bounded byte BPE encoder to a
one-block causal transformer with learned absolute positions, affine
pre-LayerNorm, packed causal online attention, QuickGELU MLP, residuals and
final LayerNorm. It returns flat [tokens,heads*head_dim] context for the
existing image/video cross-attention; no automatic special tokens or
pooling are provided. Dense weights are [input,output]. The 20-tensor
schema is token.weight, position.weight, ln1/ln2/final gain+bias,
q/k/v/o w+b, and fc1/fc2 w+b. The checkpoint parser checks exact shapes;
individual parameter spans are read on demand from one validated index.
The token embedding table need not fit in a single numeric array: only
the rows corresponding to requested IDs are fetched. Input length is
capped at 256 tokens, and all resident arrays and operations retain
their existing limits. As with other range-backed loaders, files must
be immutable during a session; size checks alone do not authenticate
same-size replacement.

The F16 test checkpoint is synthetic, not trained. The independent
Python oracle compares embeddings and final context on two sequences
(24 values total) and requires exact preservation of the first
context row when a future token changes. It checks five invalid
requests on run, interpret and native nexvm. No claim of CLIP or T5
interoperability, semantic understanding or learned image generation
is made. A named pretrained encoder adapter still needs a licensed
checkpoint, matching tokenizer/preprocessing, full layer configuration,
weight orientation and an independently measured correctness gate.

## End-to-end wiring

`lib/text_conditioned.nex` provides ng_render_text: two explicit byte
prompts (conditional and unconditional), one tokenizer table, a text
checkpoint, initial latent, flow weights and decoder. Both contexts are
encoded once, their width must match the flow config, and the existing
sampler and decoder produce latent and RGB tensors. Empty encoded sequences
are refused. The fixture uses two distinct byte prompts with synthetic
F16 checkpoints and the same deterministic initial latent; an independent
Python oracle checks 32 latent activations and four PNG frames (192 RGB
channels) and requires that changing the prompt changes the latent.
The legacy generative fixture retains its original default context,
weights, shapes and numerical/pixel requirements. This is pipeline
conformance only; synthetic weights cannot establish visual semantics,
model quality or compatibility with any released text-to-image model.

## Prompt fixture correction

Linux conformance for 09de73ed and 4ab7071e failed before invoking NEX in
the independent text-conditioned oracle: prompts ababa and abab produced
indistinguishable contexts under the periodic synthetic embedding weights.
The second prompt is now abb (IDs 256,98), which is already supported by
the same tokenizer and checkpoint. An independent NumPy reproduction of
the same layer math measured a latent L1 difference of 0.02082623975889182
versus zero for the original pair. The oracle checks context separation
before sampling and includes an identical-context negative control.
No tensor weights, model implementation, numerical tolerance, output count,
or earlier generative golden is changed. The new prompt's expected output
is computed by the independent oracle, not copied from NEX.

## SD 1.5 CLIP target

See [CLIP_TEXT.md](CLIP_TEXT.md) for the original-layout multilayer adapter and pinned external test. This is an independent text-encoder gate, not a full diffusion pipeline.
