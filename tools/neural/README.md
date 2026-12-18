# Text to image on an Apple Silicon worker · experimental

A headless assistant with an authorized Apple Silicon worker can generate a
still image from a prompt and a seed. The client can be a phone. There is
no remote service, image input, download, installation or account setup
in the worker. It requires local pretrained weights. The training data
may include well-known paintings. Prompt-only inference cannot establish
novelty or fidelity to an original painting.

## Prepare the worker

Use a trusted source checkout of this branch. Build with Go 1.23 and
`sh build.sh`. The optional host was exercised on Apple M4, 16 GB,
Python 3.11, NumPy 2.4.4 and MLX 0.32.2. In an authorized environment
with those packages missing, use a dedicated environment, for example
`python3.11 -m venv .venv` then
`.venv/bin/python -m pip install numpy==2.4.4 mlx==0.32.2`. Activate that
environment before running the examples. The core NEX build has no new
dependencies. The numerical oracle additionally uses torch and safetensors.

Provide a trusted, read-only model directory (around 2.22 GB). Confirm
the publisher terms before provisioning it. Use these exact local names.

| Relative path | Source |
| --- | --- |
| clip-sd15.safetensors | [CLIP text encoder](../../docs/CLIP_TEXT.md) |
| sd15-unet.safetensors | [SD 1.5 FP16 U-Net](../../docs/SD_TRANSFORMER.md) |
| tokenizer/vocab.json and tokenizer/merges.txt | [SD 1.5 tokenizer](../../docs/CLIP_TEXT.md) |
| taesd_decoder.safetensors | [TAESD decoder](../../docs/TAESD.md) |

The SD 1.5 weights have separate CreativeML Open RAIL-M terms. TAESD has
its own MIT terms. No weights ship in this repository. SHA-256 checks run
before model loading. Keep the files immutable during execution.

## Run from the repository root

Translate the creative brief into a concrete English description. Keep each
prompt within 256 ASCII bytes and 75 content tokens. Do not send HTML,
special tokens, image paths or URLs. Leave the negative prompt empty if
unneeded. Use a fresh output directory per attempt.

```sh
python3 -B tools/neural/render.py --nex bin/nex-darwin-arm64 \
  --weights "$HOME/nex-sd15-pesos" --out output/harbor \
  --seed 31415 --steps 20 --guidance 6.5 \
  --prompt "a candid photograph of a weathered elderly fisherman in a blue wool sweater, close up portrait, gray beard, rain drops, fishing harbor at dawn, overcast natural light, fine skin detail, shot on kodak portra 400" \
  --negative "plastic, doll, sculpture, cartoon, anime, deformed, blurry, watermark, text, 3d render"
```

Inspect `image.png` and `receipt.json`. The receipt includes both prompts
in clear text. Review before sharing. A seed fixes the initial noise for
one shape. Identical PNGs across different accelerators are not guaranteed.
Widths and heights are multiples of 64 up to 768 with at most 393216
pixels. Start at 512 by 512. Use 2–50 steps, seed 1–2147483646 and
guidance 0–20. Optional `--rescale` blends the standard deviation of
guided and conditional noise predictions, from 0 (default, disabled) to
1 (fully rescaled). It can worsen contrast.

## Execution boundary and validation

The hosted NEX VM runs tokenization, Box–Muller noise, the scaled-linear
training schedule, Karras grid, CFG, optional guidance rescale, every
DPM++ 2M update and PNG encoding. The Python coordinator exchanges NHWC
tensors at each step. MLX runs CLIP, the U-Net and TAESD on Metal. The
sampler uses binary64 arithmetic across binary32 boundaries, CLIP and
TAESD use binary32 and the U-Net uses mixed precision. This is separate
from the strict NEX DDIM reference and does not change its tolerances.
It does not implement general NEX-to-Metal compilation.

```sh
python3 -B tests/neural_sampler_check.py bin/nex-darwin-arm64
python3 -B tests/neural_metal_check.py "$HOME/nex-sd15-pesos"
```

The first test runs without weights or MLX and deliberately rejects broken
inputs. The second compares CLIP, a small denoising step and the decoder
to separate FP64 CPU implementations. Neither proves full-image parity.
Inspect facial detail, hands, count, lighting and prompt omissions in every
result. No automatic quality threshold accepts artwork. Next steps are
independent reproduction, a portable accelerator for Linux, resumable
jobs, migration of network operators to the NEX runtime and comparison
against a full VAE decoder. No learned video is provided by this worker.

## Evidence from the M4 worker

The [contact sheet](evidence/README.md) contains every distinct prompt
trial, including failed anatomy, with the original PNG and receipt for
each. Run `python3 tests/neural_artifacts_check.py bin/nex-darwin-arm64`
with NumPy and Pillow to check the files and regenerate the initial noise.
This check reads the archived PNGs only after generation. It does not
perform inference or use them as conditioning.

For explicit CPU execution, worker discovery and second-pass facial
or hand studies, see the [portable worker guide](PORTABLE.md).

[Assistant loop examples](LOOP.md) cover short image and timeline
requests, protected regions and optional hand-pose review.
