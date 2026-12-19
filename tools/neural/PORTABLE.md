# Prompt-only worker · experimental

An assistant with an authorized host can run this headlessly. No image,
mask, latent file, URL or account is accepted as part of a job. No silent
fallback between backends. This is learned still-image synthesis with
pretrained SD 1.5 and TAESD. It is separate from the DDIM reference,
the procedural examples and the original Metal-only command.

## On a provisioned Linux worker

Start from a trusted checkout of this branch. Use Go 1.23.x and Python
3.11 with NumPy, PyTorch, safetensors and packaging for CPU. Pillow is needed for
the review command. Tested package versions on macOS arm64 were
NumPy 2.4.4, PyTorch 2.12.0, safetensors 0.7.0 and Pillow 10.4.0.
Provision packages and [the five immutable model files](README.md#prepare-the-worker)
under their own licenses with the host owner's permission. Set
`NEX_WEIGHTS` to that directory. The worker does not install anything.
Allow at least 8 GB of available memory as a starting estimate for CPU.
For container hosts also check cgroup limits. Budget CPU time per job
and use a new directory for every attempt. No credentials are required.

```sh
sh build.sh
NEX=bin/nex-linux-amd64
python3 -B tools/neural/probe.py --backend cpu --nex "$NEX" --runtime-only
python3 -B tools/neural/probe.py --backend cpu --nex "$NEX" --weights "$NEX_WEIGHTS"
python3 -B tests/neural_detail_check.py "$NEX"
python3 -B tests/neural_linux_decoder.py "$NEX" --weights "$NEX_WEIGHTS/taesd_decoder.safetensors"
python3 -B tests/neural_cpu_check.py "$NEX_WEIGHTS"
python3 -B tools/neural/worker.py --backend cpu --nex "$NEX" --weights "$NEX_WEIGHTS" \
  --job tools/neural/jobs/cpu-detail.json --out output/study
python3 -B tools/neural/review.py output/study
```

For Linux ARM64 build the hosted executable from the checkout with
`CGO_ENABLED=0 go build -trimpath -o bin/nex-linux-arm64 ./cmd/nex`
and set NEX accordingly. The standard build script targets Linux x86-64
and Darwin arm64. On Apple Silicon use `bin/nex-darwin-arm64` and either
CPU or `--backend metal` with MLX 0.32.2. CUDA is an unverified option for
a compatible PyTorch installation. Probe success checks modules, imports,
model hashes and NEX compilation only. It cannot predict memory pressure.
A chat without an enabled worker cannot execute this directly.

## Write an editable job

Copy [cpu.json](jobs/cpu.json) for a plain render. The exact JSON keys
are required. Use printable English ASCII text, up to 256 bytes and
75 content tokens per prompt, excluding HTML syntax. Translate a user's
brief first. Width and height are multiples of 64 from 64 to 768, up to
393216 pixels. Use 2–50 steps, CFG 0–20 and seeds 1–2147483646.

The assistant can inspect the base once and request a repeat with up
to six alternatives under `regions`. Each region has four fields.

- `box` is [left, top, square side] in output pixels, with coordinates
  on an 8-pixel grid and side 128–288 in increments of 32.
- `prompt` describes that area. Keep subject, pose and light consistent.
- `restart` is the zero-based step to start the local pass at sigma ≤3,
  leaving at least two evaluations. For 20 steps try 8 or 9. Too early can
  replace a person or hand. Too late can leave a blurred patch.
- `seed` controls only local noise.

NEX takes the latent from the same execution, samples the square at
double resolution, adds seeded noise and restarts the DPM++ 2M solver
at first order. The selected neural backend predicts noise. NEX filters
the result back to the original size and feathers the perimeter. All
alternatives begin at the same base. They never compound or overwrite
each other. These boxes are explicit creative controls, not automatic
hand detection. NEX performs the tokenization, schedule, noise, guidance,
integration, region processing and PNG output. The neural layers are
temporary host implementations.

The output directory contains `image.png`, one `region-N.png` per request,
and `receipt.json` with prompts, source and asset hashes, timings and
memory. Review text before sharing. Keep the original even if the second
pass looks better. The review command verifies hashes and exact pixel
preservation outside each interior. It flags no change, sharpness ratio
outside 0.55–2.5, coarse layout RMS above 0.15 and mean luminance SSIM
below 0.40. These are exploratory diagnostics tuned during this study.
They cannot count fingers, certify likeness or approve an image. Inspect
eyes, jaw, wrists, all visible digits and geometry manually. Reject any
invented figure or unexplained anatomical change.

## Evidence boundary

Local end-to-end execution was measured on Apple M4 with CPU and with
Metal. Offline Docker on that same machine exercised NEX regional
kernels and a real 32×32 TAESD decoder fixture using Linux ARM64 and an
emulated Linux x86-64 executable. The Linux CI job checks the same two
contracts, fetching only the pinned MIT decoder. It does not run CLIP
or the U-Net. Full off-machine Linux execution, CUDA, automatic region
placement, identity preservation, interruption recovery and learned
video remain open. Report actual host, SHA, command and results separately.

[See the study](study/README.md) for examples with prompts, timings and
the rejected second person in the hand region.

## Streamed CPU weights on a smaller host

[Linux ARM64 instructions](DOCKER.md) describe a tested low-memory
configuration and the separate package volume. See the
[measured image and motion experiments](surface-study/README.md).

## Before provisioning a runner

Use the runtime-only probe before downloading any weights. Its exit status
checks Python host imports and the NEX executable. Its scope is `runtime`,
its verified file list is empty and `preflight_passed` stays false until
the full probe with weights succeeds. A missing transitive import is named
in `missing_import`. Linux CI pins `packaging==25.0` for the safetensors
Torch import. Run `python3 tests/neural_preflight_check.py "$NEX"` to
exercise both a missing transitive module and a working synthetic host.
