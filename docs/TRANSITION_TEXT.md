# NEX transition text input (experimental)

This research route lets a NEX program use local ASCII positive and negative prompt text instead of manually supplied CLIP token IDs. It uses the existing NEX CLIP tokenizer and the existing SD1.5 sequence renderer, not a proprietary video API or learned temporal model. Initial output is 64 or 128 pixels square; no quality or acceleration claim.

## Direct NEX entrypoint

In a fresh working directory, copy examples/creator/sd15-transition-text.json as sd15-transition.json. Supply prompt.txt, negative.txt (empty is allowed), and the original pinned CLIP assets clip-vocab.json and clip-merges.txt. Use the asset hashes in tests/clip_sd15_tokenizer_check.py. The direct NEX program parses the files locally; callers must independently verify asset hashes. Explicit positive_ids or negative_ids are forbidden when prompt_files=1.

```sh
nex run "$NEX_ROOT/tools/creator_sd15_transition.nex" 7 0
nex run "$NEX_ROOT/tools/creator_sd15_transition.nex" -2 12
```

The first command prints both contexts (77 positions each); the second prints a batch plan. Neither needs neural weights. To render, supply the three original verified checkpoints in that directory, as described in CREATOR.md, and invoke mode 3 or audited mode 6 with FPS 12. Use nex movie . 12 3 sequence.avi to mux the frames and silent audio. Modes 0, 4 and 5 also use the same context ingestion. ASCII only; unsupported characters and overlong prompts are refused. The underlying JSON reader represents booleans as numeric values; the Python driver enforces a strict integer flag.

## Durable frame recovery with text

```sh
python3 tests/sd15_sequence_resume.py --nex "$NEX" \
  --clip "$CLIP" --unet "$UNET" --decoder "$DECODER" \
  --job examples/creator/sd15-transition-text.json \
  --prompt-file "$PROMPT" --negative-file "$NEGATIVE" \
  --vocab "$VOCAB" --merges "$MERGES" --out "$OUT" --max-frames 1
```

Use the same arguments with --resume and omit --max-frames to finish. Negative text is optional here. The driver copies and verifies the tokenizer assets before NEX tokenization, resolves explicit IDs, and binds the original job and prompt/asset digests into the existing durable identity. It refuses a changed identity rather than reusing frames under a different prompt. Existing explicit-ID jobs retain their old identity; do not change a running job's source SHA or input mode. Repeated tokenization during resume is intentional. No Python inference is introduced.

## Validation

```sh
python3 tests/sd15_sequence_prompt_check.py
python3 tests/sd15_sequence_prompt_check.py --nex "$NEX"
python3 tests/sd15_sequence_prompt_check.py --nex "$NEX" --vocab "$VOCAB" --merges "$MERGES"
```

The first checks the host input contract; the second also tests hosted run/interpret without assets; the third checks 154 IDs per hosted path against the existing image tokenizer route and matches four batch/single preflight manifests. It does not independently verify the original CLIP algorithm; that remains the separate clip_sd15_tokenizer_check.py gate. Actual original-weight sequence rendering and recovery must be tested before promotion. No network calls in this new driver.
