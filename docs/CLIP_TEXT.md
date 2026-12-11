# CLIP text encoder adapter (SD 1.5 target)

The new range-backed adapter targets the text encoder in
[Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5),
not the full image pipeline. The original configuration has 49,408
tokens, 77 positions, 12 layers, 12 heads of 64 features, hidden width
768, FFN width 3072, QuickGELU and LayerNorm epsilon 1e-5.

Pinned checkpoint provenance:
- Revision: f03de327dd89b501a01da37fc5240cf4fdba85a1
- Path: text_encoder/model.safetensors (492 MB)
- SHA-256: d008943c017f0092921106440254dbbe00b6a285f7883ec8ba160c3faad88334
- [Publisher file and license](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/main/text_encoder/model.safetensors):
  the model repository declares CreativeML Open RAIL-M, separate from
  NEX's code license. No weights redistributed.

ncl_encode accepts explicit token IDs, learned absolute positions,
causal attention, two pre-LayerNorm residual branches per layer,
QuickGELU, final normalization and original HF tensor names/layout.
No tokenizer, padding mask, pooled projection or SD denoiser is
implemented by this adapter. The 77-token full context is a supported
shape, not yet a measured real-weight execution.

Weights are read in contiguous output-row blocks and transposed to
the existing matrix kernel's input-output layout. Every dot product
keeps ascending input order; each block respects existing array and
50-million-product primitive caps. The outer layer cap is 500 million
products. At output block 128, FFN input 3072 implies at most 393,216
decoded values per block (3 MiB logical FP64), plus a transposed
array, output, scratch and other activations; not peak RSS. The
generic Safetensors parser remains float-only. An explicit CLIP
mode accepts only the legacy I64 position_ids buffer with shape
[1,positions] and checks its raw bytes are exactly arange(positions).
It does not expose arbitrary I64 decoding.

The synthetic two-layer fixture uses original names and an asymmetric
FFN, tests block 1 vs block 3 bit equality and causal isolation,
compares 24 values with independent scalar math and refuses seven
invalid inputs. The new real-weight oracle requires an explicit
download, verifies the hash and exact key set (optional legacy
position IDs), compares two four-token sequences, 6,144 output
activations per tested route, with independent PyTorch FP64:

```sh
python3 tests/clip_sd15_check.py --weights /tmp/clip-sd15.safetensors \
  --download --nex bin/nex-linux-amd64 --report /tmp/clip-sd15-report.json
```

Use --mode both for hosted/reference paths. PyTorch and safetensors
are oracle dependencies only, not NEX inference dependencies.
The real checkpoint has not been downloaded or executed by the
developer. All new tests require independent execution. No text-to-image,
visual quality, full-length throughput or checkpoint compatibility
claim until the corresponding gates pass.

## Next pipeline component: scaled-linear DDIM

The [published scheduler configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/main/scheduler/scheduler_config.json)
uses 1000 training timesteps, scaled-linear betas .00085.. .012,
steps_offset=1, clip_sample=false and set_alpha_to_one=false.
Its default algorithm is PNDM, not DDIM. The new lib/sd_schedule.nex
implements only the scaled-linear schedule and a deterministic
epsilon-parameterized DDIM alternative, with explicit terminal alpha
convention and no clipping. The existing CIFAR10 DDPM stays unchanged.
Independent Decimal checks cover three grids, both terminal conventions
and skipped steps. No SD denoiser is connected yet.

## Synthetic fixture correction

Independent QA at 53f1799 found the initial suffix IDs 7 and 8 differ by
a constant -0.28125 across features; normalization eliminates that
contrast. The independent oracle measured suffix L1 8.33e-16, while
substitution of ID 9 gives 2.6407955263792857 and retains exact causal
prefix. The standalone corrected fixture passed both hosted modes at
53f1799 before the legacy I64 buffer change. The checked-in fixtures now
use ID 9; no weight, tolerance or expected-output count changes. Full
corrected candidate and real-weight tests are still required.
[Independent diagnosis](https://github.com/juanlop159/NEX/pull/55#issuecomment-7603261710).

## Conditioned denoiser work

[SD spatial transformer](SD_TRANSFORMER.md) adds original-layout conditioned attention and GEGLU, and a separate pinned real-weight spatial-block gate.

## Original ASCII tokenizer and 77-position prompt route

lib/clip_tokenizer.nex implements ASCII lowercasing, whitespace
separation, CLIP contraction alternatives, letter runs, single
digits, punctuation runs, end-of-word markers and ranked BPE.
The original vocab.json is indexed by string, merges.txt by integer
pair, with bounded open addressing. It expects 49,408 unique IDs,
48,894 unique merges and original BOS/EOS IDs. It pads with EOS to
77 positions and refuses overflow rather than truncating. Literal
special-token markup, ampersands (HTML normalization ambiguity),
angle brackets and non-ASCII bytes are refused. No Unicode/FTFY
equivalence claim; accented Spanish is not yet supported.

The [publisher tokenizer directory](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/f03de327dd89b501a01da37fc5240cf4fdba85a1/tokenizer)
is pinned by revision. The real gate downloads vocab.json and
merges.txt from that revision, verifies their independently established SHA-256, compares 616 IDs across eight ASCII prompts
with independent transformers.CLIPTokenizer and includes all
77 positions. Synthetic fixture checks 48 exact IDs and six refusals.
External transformers is a test-only dependency. No full-context
original-weight CLIP or prompt-to-image pass is established yet.

To audit the full padded context separately, run the original CLIP gate with `--full-context` and a fresh report path. It tests 118,272 activations per execution mode across two 77-token sequences. The first 1,536 activations must remain identical when the third token changes. The existing four-token gate remains the default. No full-context result is claimed until this test executes.

### Independently established tokenizer hashes

- vocab.json: e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349
- merges.txt: 9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a

[Independent audit](https://github.com/juanlop159/NEX/pull/55#issuecomment-7605577258) at 664cfc7: hosted and ARM64/QEMU synthetic 48-ID fixture, six refusals; original assets matched 385 IDs against independent Python regex and ranked-pair BPE. At a1b7196 the actual prompt entrypoint matched 154 IDs and preflight, without model checkpoints. This is not the separate 616-ID Transformers gate or a full-context model inference pass. The external gate now refuses either hash mismatch.
