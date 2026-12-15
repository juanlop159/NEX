# Vision research host for NEX

An agent can specify an editable text-to-image job, check its operation budget,
render it locally and restart at a completed DDIM step. The graph, conditioning,
sampling, skip connections and tiled decoder are NEX programs. Python 3.11+
handles the files, lifetime and verification of a local process. Inference uses
no Python ML packages. The optional Go host uses Apple's CPU Accelerate
framework for matrix products. The default host, native VM and release
artifacts retain their existing behavior.

For a bounded, resumable multi-seed project and offline browser review, see
[Creator Alpha](CREATOR_ALPHA.md). This opt-in source workflow does not alter
Vision's individual-job behavior or imply neural video quality.

## First render

Use an Apple Silicon Mac with Go and Xcode command-line tools. Work from the
source tree. Set **WEIGHTS** to a trusted directory containing the three
checkpoints in [the asset table](#local-assets). Set **TOKENIZER** to a
directory with the two pinned tokenizer files. Use new output folders.

~~~sh
sh build_vision.sh
python3 -B tools/vision.py plan examples/creator/vision-fox.json
python3 -B tools/vision.py render examples/creator/vision-fox.json \
  --weights "$WEIGHTS" --tokenizer "$TOKENIZER" --out output/fox \
  --max-steps 1
python3 -B tools/vision.py render examples/creator/vision-fox.json \
  --weights "$WEIGHTS" --tokenizer "$TOKENIZER" --out output/fox --resume
~~~

Read **output/fox/sd15.png** and **result.json**. A completed render says
**rendered**. Only a separate numerical audit can establish parity.
For a small integration check, use **vision-check.json** in a separate
output directory. Its two denoising steps yield an abstract image.
For a new scene, change the prompt, retain the seed for an A/B and start
a separate directory. Change one variable at a time.

## Contract for coding agents

Copy [the example](../examples/creator/vision-fox.json). Every key is required
exactly once. Unknown fields and wrong types fail. JSON must fit in 4096 bytes.

| Field | Contract |
|---|---|
| schema | nex-vision/1 |
| width, height | independently 64 to 512 pixels in integer multiples of 64 |
| prompt, negative | ASCII up to 256 bytes each, excluding ampersand and angle brackets. Positive prompt must contain text |
| seed | integer 1 to 2147483646 |
| steps | integer 2 to 32, leading DDIM grid, offset 1, eta 0 |
| guidance | 1 to 30. At 1 only the positive branch runs. Above 1 both contexts run |

**plan** reads the job only. The operation census counts matrix
multiply-accumulates and individual buffer bounds. It cannot predict elapsed
time, resident memory, token count or visual quality. **render** uses NEX BPE
with 77 positions per prompt, rejects overflow and stores both ID sequences.
Pass an empty string for neutral negative conditioning.

Each stdout line is a JSON event. Handle **start**, **prefix**, **step**,
**paused**, **rendered**, **verified_existing**, **interrupted** and **error**.
A successful planned pause returns zero. SIGINT and SIGTERM request a stop
and return 130. Exit status and stderr remain available in each attempt folder.
Use **--nex** to select another compatible local host. Use **--audit** on
the first attempt and every resume to preserve context, stage traces and
epsilon vectors for independent review. Keep prompts and logs private.

The output contains the exact job, numeric parameters, source and asset
fingerprints, token IDs and an ordered SHA-256 chain of step latents. An
exclusive directory lock protects writers. A complete validated record is
published by linking a synchronized temporary file. Restart from the same
checkout, binary, assets, job bytes and audit flag. A new invocation rechecks
the full prefix and recomputes text conditioning only if more steps remain.
A completed restart verifies the PNG and metadata. Failed attempts stay on
disk. For malformed input before the first checkpoint choose a fresh directory.
Hashes detect accidental changes. Use only trusted local assets and filesystems.
A 512-square step has 16,384 FP64 scalars stored as decimal JSON. Audit logs
can add tens of MB. The runtime stages model links in a private temporary
directory and never uploads assets.

## Local assets

The launcher checks all five SHA-256 values. It never fetches them.
See [Creator](CREATOR.md), [TAESD](TAESD.md) and the model's own license
before obtaining or sharing assets. No weights are included.

| File | SHA-256 |
|---|---|
| clip-sd15.safetensors | d008943c017f0092921106440254dbbe00b6a285f7883ec8ba160c3faad88334 |
| sd15-unet.safetensors | c83908253f9a64d08c25fc90874c9c8aef9a329ce1ca5fb909d73b0c83d1ea21 |
| taesd_decoder.safetensors | f0fb51dd10d41c26612c070fa0b52ea0215a5ff90792134b4971109dd713c019 |
| vocab.json | e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349 |
| merges.txt | 9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a |

## Numerical and recovery gates

~~~sh
go test ./...
go test -tags nexvision ./...
python3 -B tests/vision_check.py
python3 -B tests/vision_resume_check.py --nex bin/nex-vision-darwin-arm64 \
  --weights "$WEIGHTS" --tokenizer "$TOKENIZER" --out output/restart
~~~

The last test sends SIGTERM after the first committed step, rejects a
one-space prompt change, verifies the original file's inode and mtime,
resumes, reopens and compares all committed latents and the PNG with a clean
render. To check an uninterrupted audit, use a separate local Python
environment with PyTorch, safetensors and Pillow. Set **ORACLE** to its Python.

~~~sh
"$ORACLE" -B tests/vision_parity.py --work output/restart/continuous \
  --audit output/restart/continuous/attempt-*/render.stdout.txt \
  --weights "$WEIGHTS" --report output/restart/independent.json
~~~

The oracle consumes one uninterrupted audit stream. It independently
reconstructs noise, CLIP contexts, 32 stage markers per branch, U-Net
predictions, guidance, DDIM steps, final decoder and every RGB byte. It
uses the original 64/128 reference and a separate rectangular PyTorch graph
for wider shapes. The standard comparator requires absolute tolerance 1e-9
or relative tolerance 1e-8, plus exact RGB bytes. Parallel reduction order
can affect late trajectory values. Report any divergence.

## Engineering notes

Full spatial normalization and global attention are preserved. A query
tile covers at most 64 rows with all keys. OIHW panels hold at most
1,048,576 elements, and the combined activation bound is 12 Mi elements
per array. The last TAESD upsample uses bands with a three-input-row halo
for a five-output-pixel receptive radius. The reference decodes the entire
image. Bias follows each matrix product.

On a physical M4, repeated identical BLAS products under Go GC sometimes
changed entire rows. The exact dyadic stress test failed three runs before
the fix. The bridge now defers Go's SIGURG on the calling thread for one
product and restores the prior thread mask immediately afterward. Ten
runs of 1,024 products passed, followed by 100 matching CLIP contexts.

The following exploratory audit used commit
6653fb844835a185971036311b728756d8ef0176, Apple M4, 16 GB, macOS 27.2 arm64,
Go 1.23.12, two steps, seed 17, CFG 7.5 and the same text as vision-check.
Each row is one direct NEX render, excluding tokenizer and external oracle,
with other work running. All five passed. Use the current revision's own
reports before making a claim about another build.

| Output | Render s | Peak RSS bytes | Exact RGB bytes |
|---|---:|---:|---:|
| 64 × 64 | 9.891 | 282148864 | 12288 |
| 128 × 128 | 9.741 | 286310400 | 49152 |
| 256 × 256 | 11.814 | 327680000 | 196608 |
| 320 × 192 | 11.784 | 312950784 | 184320 |
| 512 × 512 | 40.642 | 448823296 | 786432 |

Numerical agreement measures implementation accuracy. Assess semantics,
composition, artifacts and production value separately.
