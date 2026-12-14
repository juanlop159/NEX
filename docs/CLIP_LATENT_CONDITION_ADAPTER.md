# Frozen CLIP to latent condition adapter (experimental)

This connects the existing NEX CLIP tokenizer and original-layout
CLIP text encoder to the bounded streamed image/video generator.
It learns a projection from normalized text features to the two
numeric condition coordinates used by the frozen experimental
generator. It is not an end-to-end text-to-video diffusion transformer,
not a general-language model, and not proof of prompt adherence.
The two-dimensional bottleneck necessarily discards information.

## Encoder inputs and identity

In a fresh working directory supply an explicitly compatible
caption-encoder.safetensors, caption-vocab.json (token to integer ID),
caption-merges.txt (CLIP BPE rank file), and caption-encoder.json:

    {"schema":"nex-caption-encoder/1","id":"my-encoder-v1",
     "cfg":[49408,77,12,64,3072,12,128],"merge_count":48894}

The values above describe the existing SD1.5 CLIP configuration;
use actual compatible checkpoint/config and tokenizer files, with
appropriate license. No weights are included, fetched, or implicitly
trusted. Smaller compatible synthetic configs are supported for tests.
The id is an explicit caller-declared identity. Checkpoints record id,
configuration, merge count and three file sizes. These are compatibility
checks, not cryptographic authentication; users must ensure the exact
same encoder/tokenizer bytes and provenance across splits and inference.
Same-size replacement is not detected. No mutable remote service.

The existing tokenizer supports ASCII subset only. Unsupported text,
overlong prompts, unknown pieces and empty token sequences refuse;
there is no silent truncation. Encode the prefix through first EOT
(inclusive) using the existing causal CLIP encoder, then normalize
the final EOT hidden vector to unit L2 norm. Up to 1024 features.
No CLIP projection head, pretrained image/text alignment score,
or special semantic capability is invented.

## Training and disjoint evaluation

Prepare separate caption-training-labels.json,
caption-heldout-labels.json, caption-confirmation-labels.json with:

    {"schema":"nex-caption-labels/1",
     "captions":["first supported prompt","second supported prompt"],
     "conditions_q1000":[100,-200,300,400]}

Conditions correspond to the frozen generator's actual two-dimensional
training contract; not arbitrary semantic labels. Each split 1..22
captions; training at least two. Captions must be nonempty and exact
duplicates within split refuse. Caller must also ensure disjoint
semantic provenance and no split leakage. Extraction records normalized
features, metadata and labels, not raw captions.

    nex run tools/creator_caption_extract.nex 0 0
    nex run tools/creator_caption_adapter_train.nex 0 100
    nex run tools/creator_caption_extract.nex 0 1
    nex run tools/creator_caption_adapter_eval.nex 0 1 4000

Extraction args mode (-1 no write, 0 write), split (0 training,
1 heldout, 2 confirmation); files caption-*-features.json.
Training args mode, ridge q1000000 (1..1000000); outputs
caption-adapter.json and caption-adapter-training.json.
Fit centered ridge in sample space with Gram matrix Xc Xc^T + n*ridge*I;
solve two RHS via Cholesky (at most 22x22). Convert to primal
weights and intercept, preserving the training-mean label baseline.
Features and weights are bounded, adapter carries normalized training
anchors for distance gating. The adapter is trained in NEX; encoder
and generator are frozen. No gradient updates of CLIP.

Eval args mode, split (1 heldout/2 confirmation), squared Euclidean
distance threshold q1000 (1..4000). Report
[total rows, constant SSE all, adapter raw SSE all, accepted rows,
constant SSE accepted, adapter SSE accepted, distance refusals,
range refusals]. Raw SSE includes refused predictions; matched-domain
comparison prevents hiding errors by refusing. Row diagnostics
[status, predicted condition0, condition1, nearest squared distance].
Status 1 admitted, 2 too distant, 3 outside [-1,1]. The distance
gate is a heuristic, not calibrated semantic confidence or a guarantee
of correctness. No automatic selection of thresholds on final data.

## Prompt-conditioned generation

Provide stream-attention.json (a compatible frozen #118/#119
checkpoint) and caption-prompt.txt (one supported prompt).

    nex run tools/creator_caption_generate.nex 0 123 2 4 4 2 1 1000 4000

Args mode, seed, frames (1..4), width/height (even 2..16),
steps (1..32), sampler 0 Euler/1 Heun, attention gain q1000,
squared distance threshold q1000. Encode text, predict conditions,
check range and proximity, generate directly with frozen streamed
prior from noise. No labeled datasets required during inference.
Report caption-generation.json with token IDs, predicted conditions,
distance and status. Status 1 produces caption-frame-*.png and
caption-sample.json; statuses 2/3 produce report only. Use a fresh
directory; previous images are not deleted on refusal, and multi-file
output is not atomic. Mode -1 writes nothing. Malformed inputs error.
No arbitrary prompt semantics, text rendering, identity control,
or photorealistic quality claim.

## Verification and evidence

    python3 -Bu tests/neural_caption_adapter_check.py /absolute/path/to/nex
    python3 -Bu tests/neural_caption_adapter_wide_check.py /absolute/path/to/nex

The first uses the existing synthetic two-layer CLIP fixture, a tiny
ASCII vocabulary, independent encoder forward, primal ridge elimination,
disjoint prompt splits and independently sampled RGB/latents.
Checks prompt and order dependence on constructed data, no datasets
at inference, seed replay, mismatched encoder identity, unsupported
input and distant-feature refusal. The wide test uses analytic
768-dimensional feature controls (no actual pretrained CLIP weights),
matched-domain scores, distance/range refusal and malformed features.
Both accept --route run or interpret. Optional neural audit runner
--parents now contains 14 suites.

Separate local NumPy float64 arithmetic on the tiny synthetic CLIP
fixture (not NEX execution): primal/dual coefficient max difference
1.41e-14; training constant/adapter SSE .108351/.0000129903,
held .161380375/.0002168226, confirmation .15279225/.0002054510.
Labels deliberately derived from the normalized synthetic features;
these are regression correctness controls, not learned language
semantics or evidence of visual quality. The synthetic encoder
also has feature collisions across different words. No real
pretrained weights, CLIP prompt quality, NEX runtime, native VM or
physical M4 validation in this session. No default/main/golden or
existing numeric tolerance changes.
