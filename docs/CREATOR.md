# NEX Creator — experimental workflow for code-assisted media

This guide describes the IMAGE development branch, not a released binary.
The published release and the source branch are different deliverables.
Use the [official releases](https://github.com/juanlop159/NEX/releases) and
their documented verification procedure for an installed version. Do not
bypass Gatekeeper, disable security protections, or execute unknown binaries.
An experimental source build currently uses the hosted bootstrap; see the
repository build guide. No separate generative service account is required
for the local workflows below.

## Choose the right route

| Task | Route | Current boundary |
| --- | --- | --- |
| Motion graphics, a product-photo montage, text animation | STUDIO | Procedural composition with optional user-supplied PNG/JPEG; hosted kernels, not native VM |
| Video export | STUDIO + `nex movie` | MJPEG/PCM AVI, not MP4; frame dimensions up to 1920, 128 MiB writer limit |
| Mathematical artwork | NEX graphics | Code-defined shapes and pixels, not text-to-image |
| Actual learned sample | CIFAR10 reference | Unconditional 32x32, 2–16 denoising steps; no prompt, no photorealism |
| AI video from a prompt, reference identity, camera generation | Not implemented | Do not describe as a replacement for a production video model |

The new entrypoints are development candidates until their exact-SHA
tests pass. Claude or another coding assistant can write NEX or edit JSON;
it is not a built-in text-conditioned generation model.

## First creator project

Set `ROOT` to the absolute path of a reviewed checkout containing
`tools/creator_render.nex`, and `NEX` to a compatible verified hosted
executable. Use a separate fresh directory for every render, to avoid
overwriting or accidentally packaging old outputs. Copy the sample edit:

```sh
mkdir -p "$HOME/nex-creator"
cd "$HOME/nex-creator"
mkdir study-01 && cd study-01
cp "$ROOT/examples/creator/edit.json" edit.json
"$NEX" run "$ROOT/tools/creator_render.nex" -1 0
"$NEX" run "$ROOT/tools/creator_render.nex" 25 0
```

The first command reports a JSON manifest, including width, height, fps
and number of frames. The second creates `preview.png` at one-based
frame 25. The example is a 4-second, 270x480, 12 fps motion design with
48 frames. Use the manifest after any edit; do not assume the old count.

```sh
"$NEX" run "$ROOT/tools/creator_render.nex" 0 0
"$NEX" movie . 12 48 study-01.avi
```

The render produces numbered PNGs and `resonance.wav` with exactly
matching stereo 48 kHz audio length. Audio argument 0 means silence,
1 means a simple original synthesized pad, not a music-generation model.
The tool limits full renders to 30 seconds and accepts frame rates that
divide 48000. Preflight checks the timeline and output constraints but
does not read assets or guarantee the AVI size cap; rendering prepares
assets before writing frames. Do not invoke the movie command if render
fails. To create a new version, copy the edit into another fresh folder.
A separate compatible video encoder would be needed for MP4 today.

See [STUDIO](STUDIO.md) for supported clip and effect fields. For photos,
use assets you own or are licensed to use, placed in the working directory.
An image clip covers the canvas and can animate zoom; it does not infer
new poses or synthesize content beyond the image.

## Learned sample, separate from STUDIO

Obtain the pinned original Apache-2.0 checkpoint from its publisher,
verify SHA-256, and keep it immutable while rendering. See [DDPM](DDPM.md).
NEX does not redistribute the weights. In a fresh working directory
containing `ddpm-cifar10.safetensors`:

```sh
shasum -a 256 ddpm-cifar10.safetensors
# Expected:
# 1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f
"$NEX" run "$ROOT/tools/creator_sample.nex" 17 4 8
```

Continue only after the exact hash matches. The command uses a single
seeded Park–Miller/Box–Muller noise stream, four denoising steps, and
writes `sample.png` (32x32) and `preview.png` (256x256 nearest-neighbour
enlargement, not super-resolution). Different seeds select different
unconditional samples. The seed is not intended to match another
framework's PRNG. The original model's four-step smoke test previously
passed a real-weight numerical oracle; the new seeded entrypoint needs
its own end-to-end audit. Rendering can take substantial CPU time; no
Metal acceleration or production image quality is claimed.

## Working with Claude

Ask it to plan the edit, write `edit.json`, run preflight, render a
preview, and adjust the actual supported fields before the full export.
Keep the raw edit and licensed assets, so you can reproduce each version.
Give it [CLAUDE.md](../CLAUDE.md) and the [STUDIO reference](STUDIO.md).
Do not let it invent CLI flags, claim unsupported models, or delete files
to repair an edit. Confirm before downloading weights or installing tools.

## Validation gates

`tests/creator_check.py` checks the hosted manifest, refusals, preview,
numbered frames, synchronized silent and synthesized audio, and AVI packet
structure. `tests/creator_noise_check.py` uses an independent noise
oracle, exact preview RGB comparison and refusals across hosted/native
routes. These are pending execution at the new candidate; they do not
certify a full generative-media pipeline or a replacement for Higgsfield.
