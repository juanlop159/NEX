# Local edits from a Vision checkpoint

Use a completed [Vision](VISION.md) still with its ordered step files.
The existing result remains read-only. The new job inherits the seed, size,
guidance, total steps and DDIM time grid. Change the positive or negative
prompt and select a region with a matte. A completed original can feed
many edits. Edits cannot themselves serve as originals in this version.

## Reproduce the example

Use the Apple Silicon host from `sh build_vision.sh`, Python 3.11+ and the
same pinned WEIGHTS and TOKENIZER directories as for the original.
Work from the repository root. The sample sky matte is hand-directed for
the 512 by 384 NEX alpine lake shot. Inspect it against your plate first.
For other shots substitute your own lossless, opaque, non-interlaced RGB8
PNG with equal channels and exactly the dimensions of the original.

~~~sh
export NEX_NO_UPDATE=1
PARENT=output/lake
mkdir output/matte
(cd output/matte && ../../bin/nex-vision-darwin-arm64 run ../../examples/creator/vision-sky-mask.nex)
MASK=output/matte/mask.png
EDIT=examples/creator/vision-aurora.json
shasum -a 256 "$PARENT/result.json"
python3 -B tools/vision_edit.py plan "$EDIT" --parent "$PARENT" --mask "$MASK"
~~~

The example pins a specific historical result. A fresh render will have a
different result hash even if its pixels match, because the identity includes
the build. For a different **trusted** original, copy the example to a new
file and set parent_result_sha256 to the SHA-256 of that original's result.json
including its final newline. Set EDIT to the copy. Never repin after an
unexpected mismatch without investigating. A hash checks integrity, not authorship.

~~~sh
python3 -B tools/vision_edit.py render "$EDIT" --parent "$PARENT" --mask "$MASK" \
  --weights "$WEIGHTS" --tokenizer "$TOKENIZER" --out output/aurora --max-steps 1
python3 -B tools/vision_edit.py render "$EDIT" --parent "$PARENT" --mask "$MASK" \
  --weights "$WEIGHTS" --tokenizer "$TOKENIZER" --out output/aurora --resume
~~~

Use a fresh directory outside the original. Preserve the job, matte, assets,
checkout and host through a restart. The driver revalidates every original
step, the RGB file, tokens, job and pinned result before starting. It stores
only the new suffix, always with detailed audit logs. Treat prompts and
artifacts as private. A planned pause emits paused and a completed restart
emits verified_existing. For a different matte or prompt start a separate job.

## Choosing where to fork

- fork_after counts completed original steps and must be between 1 and
  steps minus 1. Earlier forks give more freedom. A very late change can
  be subtle. With CFG 7 and a fork after 9 of 24, the suffix has 30
  U-Net evaluations instead of 48 for the whole trajectory.
- Every remaining step still evaluates the dense network. For each latent
  cell use the largest matte value across its 8 by 8 footprint. Zero
  restores all four original channels at that same absolute step, 255
  keeps the new proposal, and intermediate values blend the two.
- After decoding, composite once at full resolution using the original
  pixel matte. This preserves every protected RGB byte despite decoder
  overlap. It does not guarantee seamless boundaries or prompt adherence.
  Feather the edge for a smooth transition. This is a fork of an existing
  trajectory, without a dedicated inpainting model or an arbitrary-photo encoder.

## Verification

Use a small completed Vision job such as vision-check.json for fast controls.
The third command needs the independent Python environment with PyTorch,
Pillow, safetensors and transformers. It covers completed audit segments
including planned pauses. It requires a continuous audit record for each
segment and does not reconstruct truncated logs from killed attempts.

~~~sh
bin/nex-vision-darwin-arm64 run tests/image_external/vision_mask.nex
python3 -B tests/vision_edit_check.py --parent output/check --out output/edit-check \
  --nex bin/nex-vision-darwin-arm64 --weights "$WEIGHTS" --tokenizer "$TOKENIZER"
python3 -B tests/vision_edit_parity.py --parent "$PARENT" --mask "$MASK" \
  --out output/aurora --weights "$WEIGHTS" --tokenizer "$TOKENIZER" \
  --report output/aurora-parity.json
~~~

The independent reference recomputes both prompt tokenizations, the suffix
from the pinned parent latent, CFG, masked DDIM steps, decoding and RGB
compositing. It checks protected latents and RGB exactly. Validate the
original separately with tests/vision_parity.py when establishing provenance.

### Recovery after the final checkpoint

The driver can restore the PNG even when the last attempt receipt was lost.
The independent audit requires completed receipts, render metrics and hashed
logs for the entire edited suffix. It rejects gaps and overlaps. After that
suffix, each decoder-only replay must start at the final committed latent,
agree with the independently advanced state, report zero CLIP and U-Net calls,
and end with IMAGE and END. The report counts these replays separately in
`decode_only_attempts`. They add no DDIM steps to `history`.

Run these in the reference environment. The first command uses no weights.
The second checks the complete recovery fixture created above. Substituting
`recovery` for `recovery-audited` with a fresh report path must fail for
missing denoising history even though the two PNG files are identical.

~~~sh
python3 -B tests/vision_edit_decode_check.py
python3 -B tests/vision_edit_parity.py --parent output/edit-check/parent \
  --mask output/edit-check/black.png --out output/edit-check/recovery-audited \
  --weights "$WEIGHTS" --tokenizer "$TOKENIZER" --report output/recovered-parity.json
~~~
