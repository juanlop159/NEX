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

## Layered camera / photo animation (development candidate)

`tools/creator_camera.nex` renders a deterministic 2.5D shot with an
opaque or transparent background and an optional transparent foreground.
It does not infer depth, segment a photo, animate anatomy, invent new
surfaces or generate missing image content. Prepare the layers yourself,
using assets you own or are licensed to use. A single photograph works
with foreground set to 0. The scalar reference limits the output to
512x512, each decoded RGBA source to 1,048,576 scalar components, and
duration to 30 seconds. These are logical limits, not peak RAM or
latency guarantees. Large input images should be resized beforehand.
The file adapter uses hosted image_read_rgba; the compositing and camera
math are NEX source and are separately tested on native VM.

Try a self-contained synthetic two-layer shot, in a new directory:

```sh
mkdir camera-study && cd camera-study
cp "$ROOT/examples/creator/camera.json" camera.json
"$NEX" run "$ROOT/examples/creator/camera_assets.nex"
"$NEX" run "$ROOT/tools/creator_camera.nex" -1
"$NEX" run "$ROOT/tools/creator_camera.nex" 12
"$NEX" run "$ROOT/tools/creator_camera.nex" 0
"$NEX" movie . 12 24 camera-study.avi
```

Use the actual manifest after editing the job. The sample is 160x96,
24 frames at 12 fps, and the result is a two-second abstract motion
design, not a generated scene. Replace background.png with your own
image and foreground.png with a cutout on transparency, then set
the configuration as appropriate in a fresh folder. The required
camera.json keys are documented by the sample:
- start and finish are [horizontal pan in output-width fractions,
  vertical pan in output-height fractions, zoom, roll in radians].
- The camera interpolates with smoothstep, preserving exact endpoints.
- Background/foreground parallax factors multiply pan independently.
  Zoom and roll apply to each plane around its translated center.
- Transparent borders reveal the previous layer or the matte RGB.
  This is intentional; no inpainting or hidden pixels are synthesized.
- The kernel bilinearly samples premultiplied color and alpha to avoid
  hidden RGB bleed. Composition is in byte space, not linear light.

The preflight does not read assets. Preview and render write fixed
filenames; use a new job directory to protect previous work.
Full render writes silent stereo audio at 48 kHz for the AVI muxer.

## Longer learned sampling experiment

The prior seed-17 four-step learned sample at 108a516 was independently
reproduced twice; all 3,072 final RGB bytes matched the PyTorch FP64
oracle. The visual output resembled colored noise. It is not a useful
production image or evidence of competitive generative quality.
See [independent audit](https://github.com/juanlop159/NEX/pull/55#issuecomment-7601678793).

`tools/creator_stream_sample.nex` adds an explicit 2–64 step range with
one noise block and one current sample retained by the diffusion loop,
rather than a full noise bank and trajectory. It does not bound model
activations, decoded weights, temporary arrays, GC, or RSS. The
same checkpoint and hash verification are required as before.

```sh
# In separate fresh job folders containing the verified checkpoint:
"$NEX" run "$ROOT/tools/creator_stream_sample.nex" 17 4 8 0
"$NEX" run "$ROOT/tools/creator_stream_sample.nex" 17 16 8 0
"$NEX" run "$ROOT/tools/creator_stream_sample.nex" 17 16 8 1
```

The final argument is spacing: 0 preserves leading spacing; 1 uses
rounded full-span training timesteps 999..0. These are experimental
alternatives, not recommended production presets. More steps mean
more U-Net calls; the previous four-step run took roughly 97 seconds
on a Linux QA runner. No quality or speed improvement is claimed.
Test the first command against the previous sample's RGB, then record
real outputs and compare against an independent reference at additional
step counts and seeds. Keep the output resolutions and noise stream
explicit. A single attractive example does not establish quality.

## Depth-guided camera and repair maps (experimental)

The new depth route accepts an opaque RGB reference and a **supplied**
aligned grayscale depth map. It is not a monocular depth estimator.
Depth is camera-axis Z; black maps to depth_min and white to depth_max
linearly, not inverse depth. No hidden surfaces can be inferred from a
single view. The camera reprojects the original anchor for every frame,
rather than recursively resampling the previous frame.

In a fresh job directory, try the synthetic example:

```sh
cp "$ROOT/examples/creator/depth.json" depth.json
"$NEX" run "$ROOT/examples/creator/depth_assets.nex"
"$NEX" run "$ROOT/tools/creator_depth.nex" -1
"$NEX" run "$ROOT/tools/creator_depth.nex" 12
"$NEX" run "$ROOT/tools/creator_depth.nex" 0
"$NEX" movie . 12 24 depth-study.avi
```

The example is 96x64, 24 frames, 12 fps. Use the actual preflight
manifest after changing configuration. The job contains:
- intrinsics [fx, fy, cx, cy] in pixels; end [yaw radians, tx, ty, tz]
  is the source-to-target transform, translation in the same units
  as depth. Motion eases from identity to end.
- depth_min, depth_max, depth_band (absolute target-camera Z units);
  min_mass is a coverage threshold, not a calibrated probability.
- matte (RGB fallback), tile_height, tile_width, halo (pixels).
- reference.png and depth.png must both match the configured size.
  Preflight does not read files; actual rendering verifies dimensions
  and grayscale before writing output. Max output is 512x512.
  Use trusted images and a fresh directory.

The preview writes preview.png and repair.png. Full render writes
frame_NNN.png and repair_NNN.png plus synchronized silent audio.
White repair pixels indicate low/absent projected coverage. Black
pixels are candidates for reuse, not proof of correct identity or
lighting. A mask cannot identify all disocclusions or incorrect
geometry without additional target evidence. Each frame prints three
integer metrics: rejected pixels, scheduled tile core pixels,
halo-inclusive read pixels (overlapping halos counted each time).
Matte is only a visible placeholder, not inpainting.

`lib/depth_project.nex` includes an optional target-depth compatibility
mask for cases with independently supplied target Z. It rejects
unknown or mismatched geometry; compatibility still does not prove
semantic identity. `lib/depth_repair.nex` defines a sparse repair
interface that preserves accepted pixels and writes only rejected
pixels from caller-supplied halo-shaped HWC payloads. It does not
contain a generative repair model. A global attention or normalization
operator may require context beyond any chosen finite halo.

## Optional classical repair and masked learned experiment

The depth video route now accepts optional `harmonic_iterations` (0..512,
default 0) and `harmonic_tolerance` (positive, at most 1; default .001).
Use examples/creator/depth_harmonic.json as depth.json in a new directory
with the existing depth_assets.nex example. The default 0 preserves the
earlier matte-only behavior and its telemetry. With repair enabled,
each frame prints the previous rejected/core/read counts followed by
solver status, maximum iterations across channels, and maximum absolute
equation residual. Status 1 means converged to the requested residual
or no holes; 2 means the bounded solve did not reach the tolerance
(approximate completion); 0 means no retained anchor and the matte is
kept. The white repair mask always records the original coverage
decision, even if the resulting RGB has been filled.

The solver extends retained colors using a four-connected discrete
harmonic equation with natural image-border degree and fixed known
samples. It initializes with a deterministic nearest-anchor BFS and
solves only unknown pixels with conjugate gradients, then recomputes
the actual residual. It does not infer texture, objects, lighting,
identity or physical hidden surfaces. The work cap is 50 million
hole*channel*iteration units, not total operations or a latency bound.
An all-missing frame has no solution chosen by this interface. Do not
treat interpolation as generative AI or assume a small residual implies
a perceptually correct repair.

A separate learned inpainting research entrypoint,
`tools/creator_inpaint.nex`, accepts a 32x32 RGB reference.png and a
matching binary repair.png (white=repair, black=keep). It uses the
same separately downloaded, hash-verified original CIFAR10 checkpoint
and explicit seed/step/scale/spacing settings as creator_stream_sample:

```sh
"$NEX" run "$ROOT/tools/creator_inpaint.nex" 17 16 8 1
```

Run in a fresh directory. It writes completed.png and an enlarged
completed_preview.png, and reports retained pixels and U-Net calls.
The original known RGB bytes are restored exactly, including after
quantization. For a completely black mask, no checkpoint is accessed;
for a completely white mask, the unconditional stream is used.
For a mixed mask, the known region is forward-noised at the current
noise level and reimposed after every reverse step, using fixed anchor
noise. This has the correct one-time Gaussian marginal, not a validated
conditional posterior, trained inpainting model, or RePaint algorithm.
Every mixed-mask step evaluates the full U-Net; the sparse geometric
tile planner is not a sparse neural execution backend. No visual quality
claim is made. Model weights are not redistributed. Do not upscale the
result and describe it as higher-resolution generation.

Focused validation: harmonic_fill_check.py compares against exact
rational Gaussian elimination, including edge holes and no anchors;
masked_diffusion_check.py checks exact mask endpoints, rational
forward marginals and the no-checkpoint all-known path. The hosted
adapter tests do not prove mixed-mask learned quality; that requires
real checkpoint inference and independent numerical/visual comparison.

## Experimental SD1.5 explicit-token job (unvalidated real pipeline)

The new `tools/creator_sd15.nex` connects the original-layout CLIP
adapter, the bounded four-level SD U-Net, deterministic DDIM and
the existing SD1/SD2 TAESD decoder. It accepts explicit CLIP IDs,
not natural text, and produces a fixed 64x64 image from an 8x8
four-channel latent. This is a research integration candidate;
the complete original-weight U-Net and trajectory have not yet passed
the external gate. 64x64 latent (512x512 output) is not supported.

In a fresh directory, copy examples/creator/sd15.json to sd15.json.
Verify all three separate checkpoint files against the pinned SHA-256
in [CLIP_TEXT.md](CLIP_TEXT.md), [SD_TRANSFORMER.md](SD_TRANSFORMER.md)
and [TAESD.md](TAESD.md); use filenames clip-sd15.safetensors,
sd15-unet.safetensors and taesd_decoder.safetensors. They retain
their separate licenses and are not redistributed. The first two
tokens sequences in the example are explicit IDs, not a claim of
a semantically correct tokenization.

```sh
"$NEX" run "$ROOT/tools/creator_sd15.nex" -1
"$NEX" run "$ROOT/tools/creator_sd15.nex" 0 > sd15-latent.log
```

Preflight checks the job schema values without touching weights.
Rendering requires seed 1..2147483646, 2..32 steps, guidance 0..30,
positive_ids and negative_ids of 1..77 integer IDs each.
Guidance 0 selects negative only; 1 selects positive only;
other values evaluate both branches at each step and use
epsilon_negative + scale*(epsilon_positive-epsilon_negative).
Only needed CLIP contexts are evaluated, once per job. No hidden
per-step noise: Park-Miller/Box-Muller initial latent, leading
DDIM grid offset 1, eta=0, no clipping, terminal alpha=alphas[0].
The original TAESD accepts the SD scaled latent directly; no
division by the full VAE scaling factor. Output sd15.png and
256 serialized final latent values followed by manifest. No
semantic-quality claim, no text tokenizer, no production API.
The preflight test requires no downloaded weights.

## Natural ASCII prompt entrypoint (experimental)

The explicit-ID job remains supported. A separate
`tools/creator_sd15_prompt.nex` uses the original CLIP vocabulary
and merge data, without a Python tokenizer at inference time.
In a fresh directory, copy examples/creator/sd15-prompt.json,
prompt.txt and negative.txt from the examples directory. Obtain
vocab.json and merges.txt from the pinned SD1.5 tokenizer revision
in CLIP_TEXT.md and name them clip-vocab.json and clip-merges.txt.
Verify the exact file hashes listed in CLIP_TEXT.md before use.
The model checkpoints have the same names and pinned hashes as
the explicit-ID route.

```sh
"$NEX" run "$ROOT/tools/creator_sd15_prompt.nex" 1
"$NEX" run "$ROOT/tools/creator_sd15_prompt.nex" -1
"$NEX" run "$ROOT/tools/creator_sd15_prompt.nex" 0 > sd15-latent.log
```

Selector 1 prints 154 token IDs (positive then negative, each
77 positions); -1 validates job and tokens and prints the manifest.
Neither accesses model weights. 0 uses the same bounded renderer
and writes sd15.png. The prompt route is deliberately ASCII-only,
max 256 bytes per prompt, and rejects overflow, HTML entity syntax
and angle brackets. No silent truncation or Unicode approximations.
The full 77-position route and natural prompt render require
independent execution; no semantic quality or throughput claims.

## Opt-in cross-attention reuse

Either SD15 job JSON may include `"kv_cache_bytes": 33554432`
(32 MiB). Default zero preserves the previous manifest and
uncached route. Range 0..67,108,864 integer bytes. Preflight
reports the supplied budget, planned logical bytes, retained
pairs and avoided pair projections over the requested steps.
A render checks actual populated cache and avoidance counters
against the plan. The budget covers only decoded cross-attention
K/V payload, not total process memory or model weights.
No cache survives between jobs. Both prompt and explicit-ID
entrypoints use the same planning function. The existing
no-weight test now includes three active-context/full-budget
plans, a one-byte budget and invalid-budget refusals.

This opt-in policy is experimental, pending independent numerical
and paired real-weight timing tests; see SD_TRANSFORMER.md.

## Offline SD resource inspection and exact cache allocation

```sh
"$NEX" run "$ROOT/tools/creator_sd15_plan.nex" 8 77
"$NEX" run "$ROOT/tools/creator_sd15_plan.nex" 64 77
```

The arguments are latent side (8/16/32/64) and context positions
(1..77). The 32-stage JSON ledger is a static baseline estimate
without K/V caching. It includes dense MAC upper bounds,
logical matrix/kernel elements (not physical bytes read), maximum
single activation elements, retained skip elements and modeled guard
violations. The eight fields of each stage are ordinal, output
elements, retained skips, MACs, logical kernel elements, maximum
activation, guard violations, MAC-bearing calls. It omits biases,
normalization, allocator overhead, actual I/O, padding savings and
runtime timing. Shape allowed only describes the existing top-level
shape guard; zero modeled violations does not guarantee execution.
32/64 latent sizes are hypothetical, not render support.

Either job JSON may optionally specify integer
`"kv_cache_policy": 1` together with kv_cache_bytes. This selects
the exact global allocation maximizing retained logical bytes,
then pair count, across the active context branches. Policy 0
(default) retains the previous equal-split behavior. Both policy
routes reuse the same execution and preflight plan, and output
manifest adds the policy field only when policy 1 is chosen.
No change in precision or actual speed is claimed before validation.

## Resumable single-context image integration diagnostic

After the independent full original-weight U-Net gate passed at
61b94ea (8x8 latent, four synthetic tokens, 256 epsilon outputs,
max abs error 1.0103e-14), this diagnostic extends the staged
state machine through CLIP encoding, two or more DDIM steps, and
TAESD decode. The initial target is 64x64 output, explicit IDs,
guidance=1 only, no K/V reuse. All model/scheduler operations run
in NEX; Python test-only harness persists state and launches fresh
processes. Context and latent are saved once at initialization,
each U-Net segment is committed atomically, and each completed
DDIM step is committed separately. No silent rerun of completed
steps. Preserve the same work directory, exact build, checkpoint
hashes, seed, token IDs and steps.

```sh
python3 tests/sd15_creator_resume.py --clip /tmp/clip-sd15.safetensors \
  --unet /tmp/sd15-unet.safetensors --decoder /tmp/taesd_decoder.safetensors \
  --nex bin/nex-linux-amd64 --work /tmp/sd15-creator-job \
  --steps 2 --seed 17 --segment-stages 1 --max-segments 8
```

Repeat with the same arguments and a positive max-segments (or 0
to finish) to resume. Each successful stage or scheduler update
counts as one segment. Job identity and state hash are checked
under an exclusive local lock. Use a fresh dedicated directory
for a new job. After all steps the tool decodes and publishes
sd15.png and render-report.json. The report says rendered_unverified,
not independent end-to-end numerical parity or visual quality.
The synthetic restart test uses two DDIM steps and compares all
128 final latent values against a scalar independent oracle.
No real rendered result has been verified on this candidate.

The resumed job now also retains initial latent, each epsilon and
each post-update latent (and their hashes) for independent audit.
A completed render is idempotently returned after verifying the
persisted state and image hash. On the exact same source commit,
run the separate FP64 gate after render:

```sh
python3 tests/sd15_creator_parity.py --clip /tmp/clip-sd15.safetensors \
  --unet /tmp/sd15-unet.safetensors --decoder /tmp/taesd_decoder.safetensors \
  --work /tmp/sd15-creator-job --report /tmp/sd15-creator-parity.json
```

It independently reproduces Park-Miller/Box-Muller initial noise,
CLIP, every original-weight U-Net prediction and sampled stage
trace, deterministic DDIM updates and TAESD decoder. It requires
all 12,288 RGB bytes to match exactly after the reference rounding
rule. Existing independent gates retain their original default
inputs and tolerances. No real execution or parity result claimed
yet; preserve any numerical or RGB mismatch rather than relaxing
the gates. The output may not be semantically meaningful at this
experimental scale and step count.

## Original-weight evidence and CI routing

The complete 64x64 two-step rain job passed the independent FP64
and exact RGB gate at 09b2d008d75b605b7ff9b14e9b9866f43cf8dde0
([audit](https://github.com/juanlop159/NEX/pull/55#issuecomment-7608562698)).
Linux x86-64, 77 explicit IDs, seed 17, guidance 1, t=501 then 1.
All 59,136 CLIP values, 512 epsilon values and 12,288 RGB bytes
passed. Final latent max error 1.24345e-14. PNG SHA-256:
255214bc316657d9a4e9b3aca13ec61f6f644056176f9ae9de5a4202e1a8d4ae.
Visual result was abstract/blurry, not a recognizable rain scene.
This proves numerical integration, not semantic quality.

The exact HEAD CI subsequently exposed three hosted process fixtures
incorrectly entering the native no-argument corpus. They now have
an explicit hosted-only registry and an executing harness in test.sh
and image_qa.py. The native historical corpus checks membership before
executing; historical goldens are untouched. Native IMAGE oracles
remain a separate set. This correction awaits fresh CI execution.

## Experimental 128x128 recovered trajectory

The diagnostic runner now accepts --latent-side 16 (default 8 is
unchanged). It selects the extended range-backed decoder only for
16-side input, preserves guidance=1 and the deterministic DDIM route,
and records the actual side in the immutable job identity. The
independent end-to-end oracle accepts either 8 or 16 and retains all
original tolerances. Use a NEW work directory and the exact new build:

```sh
python3 tests/sd15_creator_resume.py --clip /tmp/clip-sd15.safetensors \
  --unet /tmp/sd15-unet.safetensors --decoder /tmp/taesd_decoder.safetensors \
  --nex bin/nex-linux-amd64 --work /tmp/nex-sd15-128 \
  --latent-side 16 --steps 2 --segment-stages 1 --max-segments 8
```

Repeat same job until complete; run sd15_creator_parity.py with the same
weights and work directory. Do not migrate the already validated
09b2d00 job. Existing 16 MiB snapshot cap remains, so a real large-state
job may be refused if its serialization exceeds that cap. No claim of
original-weight success yet. New synthetic oracle compares all 192 trace
fields, 1,024 epsilon and 1,024 post-step latent values across two steps
and fresh processes. Real decoder-only 128px parity is a prerequisite
(see TAESD.md). More steps and CFG are still separate quality work.

## Direct NEX image jobs for coding agents

Both Creator job entrypoints accept optional latent_side 8 or 16.
The default 8 preserves its old manifest. A 16-side job is experimental:
preflight reports 128x128 output, total baseline U-Net MAC upper bound
across active branches/steps (no cache discount), max single U-Net
activation elements and experimental_resolution=1. These are estimates,
not wall time or total memory. The same job may use guidance 0..30,
2..32 steps and the existing explicit K/V budget/policy. Unlike the
staged diagnostic, direct inference supports CFG but is not restartable.

Example job: examples/creator/sd15-prompt-128.json. Copy it to
sd15-prompt.json in a dedicated job directory, use prompt.txt and
negative.txt, and place or link the five verified assets there.
From that directory, using the exact built executable:

```sh
"$NEX" run "$ROOT/tools/creator_sd15_prompt.nex" -1
"$NEX" run "$ROOT/tools/creator_sd15_prompt.nex" 0 > latent.log
```

The render writes sd15.png and prints final latent then manifest.
Do not claim the example is photorealistic or validated at 128px.
It is a configuration for future quality experiments, potentially slow.
The direct route, higher resolution and normal CFG require their own
original-weight validation. The audited 64px two-step resumed result
is not equivalent to this direct route.

Local/preview installation now stages tools/ alongside lib/ and the
other data directories; CI exercises the installed no-weight preflight.
The legacy signed auto-update archive remains unchanged and is not
certified to distribute Creator. See RELEASE.md. For an existing version
directory the installer still refuses mismatched contents; do not
overwrite an installed 0.0.18 directory to test this development branch.

## Dual-context resumable guidance (experimental)

The diagnostic now accepts --guidance 1..30 (default 1). Values above
1 use two separate immutable contexts; --negative-ids supplies the
negative token sequence. Guidance 1 preserves the previous single
branch route. The direct Creator route still supports 0..30; the
resumable diagnostic does not support the guidance-0 endpoint yet.
Negative and positive CLIP outputs are each committed once. Each
step predicts negative epsilon, persists it and its trace, then
predicts positive epsilon. All neural and guidance arithmetic is
in NEX; mode 6 computes CFG and DDIM with no weights open. The
snapshot identity includes guidance and negative IDs when active;
all branch outputs/hashes are retained for the independent FP64
oracle. Existing single-branch audit remains valid for its own SHA.

For a new two-context job use the existing runner with e.g.
--guidance 7.5 --negative-ids 49406 49407 and a NEW work directory.
For natural-prompt quality tests, supply the actual two 77-position
sequences from the tokenizer (including EOS padding), not these
short example IDs. The new synthetic oracle interrupts exactly
between branches and inside the positive branch and checks all
predictions, guided epsilon and updates. No original-weight CFG
render or speed claim. Both latent sides 8 and 16 remain candidates;
the 16 MiB snapshot cap remains unchanged and may reject large jobs.

## Agent-facing resumable prompt inputs

The hosted diagnostic accepts --prompt-file and optional --negative-file
(empty if omitted), plus --vocab and --merges pointing at the two pinned
CLIP tokenizer files. The verified tokenizer runs in NEX with selector 1;
Python only stages local bytes, checks hashes and parses the 154 emitted
IDs. The actual 77-position positive and negative arrays and prompt/asset
hashes are recorded in job identity. No downloads, no remote API, no
silent truncation or Unicode normalization. The ASCII limit is 256 bytes
per prompt; the tokenizer also refuses overflow beyond 77 positions.
Explicit --ids/--negative-ids still work as before. Use a new job directory
when changing prompt, seed, weights, guidance or source build.

```sh
python3 tests/sd15_creator_resume.py --clip "$W/clip-sd15.safetensors" \
  --unet "$W/sd15-unet.safetensors" --decoder "$W/taesd_decoder.safetensors" \
  --nex "$NEX" --work "$JOB" --prompt-file prompt.txt --negative-file negative.txt \
  --vocab "$W/clip-vocab.json" --merges "$W/clip-merges.txt" \
  --latent-side 16 --guidance 7.5 --steps 2 --max-segments 8
```

This route retokenizes on each invocation, but does not repeat committed
CLIP or U-Net work. The no-weight protocol tests and original-tokenizer
oracle cover the input boundary separately. Real CFG/128px image quality
still requires evaluation. The persistence harness is still Python.

## Offline recovery resource ledger

```sh
"$NEX" run "$ROOT/tools/creator_sd15_resume_plan.nex" 16 77 77 16 7.5 3
```

Arguments: latent side, positive positions, negative positions, steps,
guidance and stages per committed segment. The JSON estimates total
prediction calls, committed segments (excluding initialization/decoder),
maximum numeric scalar count in a stage snapshot and whole trajectory,
retained context/history counts, and baseline dense U-Net MACs. Only
sampled committed cuts count. These are logical counts, not serialized
bytes, wall time or measured memory. The existing 16MiB byte guard is
reported separately and remains enforced; no claim the full job fits.
This supports decisions about segment granularity before model access.
The independent oracle checks 12 cases and five refusals.

## Durable recovery directory (host diagnostic)

Optional --state-dir points to an existing dedicated local directory
on a filesystem that actually survives the executor lifetime (for
example a mounted SSD or persistent volume). The trajectory and its
lock live there; --work keeps logs and the final PNG/report. No
network uploads, automatic mirror or fallback. Both directories are
locked, and a conflicting local trajectory is rejected. Resume with
the same --state-dir and exact job identity even if a new --work is
needed after executor loss. The parity command accepts --state-dir
too. A lost executor cannot be recovered if the volume itself was
lost; verify persistence independently before long runs. Never create
an empty replacement mount and assume it holds the old trajectory.
Older jobs continue to use --work as before. No snapshot migration
across source/binary identities. Final render report is atomically
written; output PNG and report are separate commits. Python remains
host orchestration; all neural computation is unchanged.

Use --resume-only when a committed job must already exist. This refuses
an empty replacement state directory instead of silently initializing a
new job. The synthetic two-step oracle now deletes its first disposable
workspace and resumes against the same authoritative trajectory, then
checks all 128 independent final latent values. This does not simulate
loss of the durable filesystem itself.

## Adaptive checkpoint planning (offline)

```sh
"$NEX" run "$ROOT/tools/creator_sd15_cut_plan.nex" 16 77 0 8 4000000000 4194304
```

Arguments: latent side (8 or 16), context positions, completed stage
(0..32), maximum stages per segment (1..8), maximum dense MAC upper
bound per segment, maximum numeric fields per stage snapshot.
The exact dynamic program minimizes the number of committed cuts,
then the total numeric fields written. Each result record contains
target stage, segment MAC upper bound and snapshot numeric fields.
A feasible=0 result means no path under those budgets; no implicit
relaxation. A completed stage 32 has a feasible empty plan.
Positive/negative contexts can be planned independently. The planner
uses at most 256 candidate transitions; an independent forward search
checks optimality and infeasibility. Estimates are not disk bytes,
RSS, wall time or measured savings. The 16MiB actual snapshot byte
guard still applies. The existing fixed-segment executor is unchanged;
this is an offline planning capability, not automatic dispatch yet.

### Optional adaptive executor dispatch

The recovered original-weight runner accepts both
--segment-mac-limit and --snapshot-values-limit together with
--segment-stages (now the maximum gap when adaptive mode is on).
It calls the NEX planner before inference and independently checks
the returned boundaries and logical budgets. Positive and negative
contexts use separate plans, reused across diffusion steps. A partial
job can replan from its committed stage under new budgets, without
changing neural inputs or checkpoint identity. Impossible budgets
fail closed; no automatic relaxation. Both flags omitted retains the
previous fixed-step behavior. Example addition to the existing command:

```sh
--segment-stages 8 --segment-mac-limit 4000000000 --snapshot-values-limit 4194304
```

The planner's logical field limit is not the serialized byte limit;
the existing 16MiB runtime guard still applies. This dispatch uses
the original SD widths only. No real-weight adaptive run or measured
speedup is claimed. Hosted orchestration remains Python.

## Lossless compact stage exchange

For freshly advanced down-path stages 2..13 the current activation
is also the last retained skip. The Creator process protocol emits
it only once (NEX-SD-STATE/2, final skip length -1), reconstructing
the duplicate on the host. The next ephemeral input may omit that
same proven duplicate using an explicit last-skip-alias/1 marker.
The NEX restore validates the stage and expected shapes; v1 remains
supported. Persisted trajectory JSON, hash and neural arithmetic
are unchanged. Resumed stages no longer parse the initial latent
or allocate a start state before restoring, and a single-branch
DDIM update no longer parses the unused context. This is not a new
snapshot storage format or permission to exceed the 16MiB guard.
The test checks eight cuts, exact canonical state against full
input and continuous execution, and malformed aliases. It measures
synthetic input and output bytes elided against the unchanged v1 wire
encoder; wall/RSS improvement not claimed.

The official hosted suite also executes paired fixed/adaptive synthetic
trajectories at guidance 1 and 7.5, including unequal context lengths.
The internal test runner receives explicit context width 5; actual SD
CLI remains fixed at 768. The planner uses original-width cost estimates
to select valid stage cuts even in this reduced-width fixture. Compare
all arrays, traces and numerical hashes, excluding only log filenames.
This is an invariant test, not an original-weight performance benchmark.


## Correlated latent sequence experiment (SD1.5)

`tools/creator_sd15_transition.nex` renders one independent image per
frame using a shared pair of seeded Gaussian initial latents. The frame
coordinate is zero-based. For t=frame/(frames-1), the intermediate
noise is ((1-t)*a+t*b)/sqrt((1-t)^2+t^2). The endpoints are the original
seeded noise exactly. The normalization maintains unit marginal variance
under the ideal independent standard-normal assumption; the deterministic
Park–Miller streams are not certified independent. This does not guarantee
semantic continuity, physical motion, or temporal consistency after
denoising. It is not a trained video model.

Use a fresh job directory and copy the existing explicit-ID SD15 example
to sd15-transition.json, then add end_seed (different from seed) and frames
(integer 2..120). Example:

```json
{
  "seed": 17, "end_seed": 73, "frames": 5,
  "steps": 2, "guidance": 1, "latent_side": 8,
  "positive_ids": [49406,3306,1002,49407],
  "negative_ids": [49406,49407]
}
```

```sh
"$NEX" run "$ROOT/tools/creator_sd15_transition.nex" -1 2
"$NEX" run "$ROOT/tools/creator_sd15_transition.nex" 1 2
"$NEX" run "$ROOT/tools/creator_sd15_transition.nex" 0 2
```

Modes -1 (preflight) and 1 (initial latent inspection) require no
checkpoints and write no images. Mode 0 requires the same three pinned,
separately verified checkpoints as the explicit-ID job; it writes
transition.png (64x64, or experimental 128x128 with latent_side=16).
Use separate directories for different frames to avoid overwriting.
Single-frame mode repeats CLIP and U-Net work for each invocation.
The full-sequence mode below reuses CLIP contexts and a validated U-Net
source descriptor. The U-Net still executes for every denoising step of
every frame, and its K/V cache remains per frame. Neither counter is a
wall-clock prediction.

`tests/creator_sd15_transition_check.py` is an independent scalar oracle
for the ten frame latents at both resolutions, preflight cost accounting
and invalid input refusals. It runs in hosted conformance, without model
downloads. A passing result validates only these numerical contracts.
Real-weight endpoint identity and measured image/temporal quality remain
separate required gates.


### Full sequence export (experimental)

In a fresh job directory containing the same verified immutable weights
and sd15-transition.json, preflight the complete sequence at 12 fps:

```sh
"$NEX" run "$ROOT/tools/creator_sd15_transition.nex" -2 12
"$NEX" run "$ROOT/tools/creator_sd15_transition.nex" 3 12
"$NEX" movie . 12 5 transition.avi
```

The second argument in modes -2 and 3 is the frame rate (integer 4..60,
must divide 48000). Maximum duration is ten seconds, up to 120 frames.
Mode -2 does not access weights or write media. Mode 3 writes frame_000.png
onward and a stereo silent resonance.wav at 48 kHz. The manifest includes
the total U-Net calls, active CLIP encodings (one or two per sequence),
and samples per audio channel. Use the actual manifest count in the movie
command (5 is the example), and do not mux if rendering fails or if any
frame is missing. Partial renders are not resumable in this route;
do not reuse a directory containing previous output. Muxing uses the
existing hosted MJPEG/PCM AVI encoder, not a learned video model.

The no-weight CI oracle covers both resolutions, all three guidance
routes and multiple frame rates. The separate real-weight integration
gate is deliberately opt-in because it runs six full 64px image trajectories:

```sh
python3 "$ROOT/tests/sd15_transition_render.py" --nex "$NEX" \
  --clip /path/clip-sd15.safetensors --unet /path/sd15-unet.safetensors \
  --decoder /path/taesd_decoder.safetensors --out /path/new-sequence-evidence
```

It verifies all three checkpoint hashes before creating the output
directory, compares batch and individual RGB pixels at each position,
checks silent audio and AVI packet structure, and retains actual media
and SHA-256 evidence. It is a same-engine integration gate, not an
independent neural oracle or perceptual evaluation. No speed or video
quality claim until measured. A three-frame 64px result is an experiment,
not a competitor to a trained text-to-video model.


### Physical Apple Silicon validation (staged)

The real-weight integration gate supports three phases, each in a new
output directory, so a device can be tested without immediately running
six trajectories:

- `--phase first`: one endpoint image, manifest and PNG size checked.
  Status is rendered_unverified, not numerical parity.
- `--phase batch`: three frames, silent audio and AVI structure checked.
- `--phase full`: batch plus three fresh single-frame invocations with
  exact decoded RGB equality (default).

Every successful invocation records isolated process wall time and peak
RSS (macOS bytes, Linux KiB converted to bytes), with the source commit,
binary hash, platform, weights and job. RSS does not measure GPU use
or all system memory. Adjacent RGB-byte differences are diagnostics,
not a temporal quality metric. The optional `--latent-side 16`,
`--steps 4` and `--guidance 7.5` change the workload; do not compare
their timing directly with the default 64px two-step route.

Use an exact reviewed source checkout and build its binary with
`sh build.sh`. Run `python3 tests/creator_sd15_transition_check.py
bin/nex-darwin-arm64` first (no weights). Python 3.11+ is needed for
the evidence harness. Existing local weights can be passed directly;
the harness verifies their pinned hashes, never downloads or modifies
them, and uses symlinks rather than duplicating the files. Run the
first phase before the batch or full phase on constrained machines.
Keep report.json, timings.json, identity.json and actual PNG/AVI files.
A failed gate is a blocker; retain errors rather than widening
tolerances or making a quality claim. See docs/DIRECTION.md for
independent 128px image parity and performance gates.


### World-addressed motion-conditioned initial noise (experimental)

The optional pan field is [dy,dx], total signed integer crop displacement
in latent pixels, bounded by the latent side (8 or 16) on each axis.
With pan present, end_seed must equal seed. Without pan, the original
different-seed bridge remains unchanged. The world field has dimensions
(side+abs(dy)) by (side+abs(dx)) by four channels; no full world tensor is
allocated. Integer crop offsets follow a signed nearest-integer ramp
(half steps away from zero). New borders are sampled from the same
addressable Gaussian stream; overlapping world coordinates keep their
exact values across frames, without wraparound, interpolation-induced
variance reduction, or accumulation of resampling error. Positive dx
moves the crop right, not the depicted content right. A zero pan gives
the original seed's noise at every frame.

Copy examples/creator/sd15-transition-pan.json to sd15-transition.json
in a fresh directory. Use mode 1 to inspect a frame's initial latent,
mode -2 to preflight a sequence, and mode 3 to render it as above.
Manifest noise_mode is world-pan and includes both signed offsets.

The hosted no-weight test compares 40 crops with an independently
generated full world field, verifies overlapping channels exactly,
and checks eight manifests plus four invalid configurations.
For a real-weight comparison add --pan 0 2 to the existing staged
tests/sd15_transition_render.py command; preserve resolution, steps,
guidance and seed across matched comparisons. The absence of jitter
in the initial noise does NOT prove stable decoded images or camera
motion. An image U-Net may transform shared latent regions differently
depending on context, and integer motion can cause visible steps.
This is a controllable hypothesis for subsequent evaluation, not
a trained temporal model or a quality benchmark against video services.


### Matched world controls and exact render reuse (experimental)

Independent audit of 6973719 found that changing pan also changes the
world stride: the initial crop for pan [0,2] and pan [0,0] shared only
32 of 256 values in the 8x8 fixture. Therefore zero-pan is not a matched
stationary control. Keep pan, seed, geometry and all other inputs fixed
and set hold_frame to an integer in [0,frames). This freezes the crop
at that exact sequence position without changing the world dimensions.

For pan jobs only, optional reuse_identical=1 skips neural inference and
decoder work when successive integer crop coordinates are equal. This
is exact input identity, not an approximate image cache. CLIP context,
weights, scheduler, guidance and all other settings are invariant within
a job; source checkpoints must remain immutable. Only the preceding
decoded RGB is retained. The same frame count and silent PCM length are
written even if some images reuse RGB. With reuse absent or zero, every
frame is evaluated, including a held control. Single-frame mode always
renders its requested crop; the manifest sequence cost is a hypothetical
complete batch. unet_calls is per evaluated frame, sequence_unet_calls
is the planned total for the batch, evaluated_frames/reused_frames count
logical frame evaluations and reuse. Batch checks the actual evaluation
count. This does not accelerate distinct crops or prove GPU performance.

Example: five frames, pan [0,2], two denoising steps and guidance 1:
offsets 0,1,1,2,2; 3 evaluations instead of 5, 6 instead of 10 U-Net
calls. A matched hold_frame=0 control with reuse evaluates once.
These are exact planned counts, not measured wall-time speedups.
Integer steps may visibly freeze; don't confuse repeat-frame elimination
with generation of smooth motion.

The existing no-weight oracle adds 54 matched-control crops, 42
manifests and eight refusals; the staged real-weight harness accepts
--hold-frame 0 and --reuse-identical with --pan. Compare identical
jobs with and without reuse for performance (full mode independently
renders all three frames and checks exact RGB). Compare moving vs
held crop without reuse for the matched motion experiment. For the
three-frame harness, pan [0,1] gives a repeated adjacent crop.
Retain timings, PNGs and AVI, and verify the same source/binary/weights.
No semantic or real-time generation claim is made.


### Durable frame-level sequence execution

For long jobs use the separate developer driver tests/sd15_sequence_resume.py.
It keeps an atomic, SHA-256 checked prefix of committed PNGs in the output
directory. A restart on the same local filesystem verifies source commit,
binary, pinned weight hashes, job, fps, platform and every committed PNG.
An interrupted, uncommitted frame is recomputed; previously committed
frames are not. A completed report is checked rather than regenerated.
The driver requires Python 3.11+, a clean tracked checkout, trusted local
immutable weights and exclusive use of the output directory. The advisory
lock prevents two concurrent cooperating drivers from writing the same job.
No remote model downloads or inference calls.

Example (use actual paths to existing weights and a new output directory):

```sh
python3 tests/sd15_sequence_resume.py --nex bin/nex-darwin-arm64 \
  --clip "$CLIP" --unet "$UNET" --decoder "$DECODER" \
  --job examples/creator/sd15-transition-pan.json \
  --out "$OUT" --fps 12 --max-frames 1
```

To continue, rerun the same command with --resume and omit --max-frames
(or set it to 1 again to advance a single frame). Do not change the source,
binary, model, job or platform mid-sequence. Use a new directory for a
different experiment. Store OUT on persistent local storage, not an
ephemeral cloud executor. A power loss before the current frame's state
commit can require re-rendering that frame. This does NOT yet checkpoint
inside a single frame's U-Net; it is complementary to the existing
single-image segmented trajectory driver.

Mode 4 of creator_sd15_transition.nex checks all numbered PNG dimensions
and writes silent synchronized WAV without loading any neural weights.
The driver runs this and the existing NEX movie command in a temporary
directory, validates the RIFF packet order, PCM and JPEG markers, then
commits the WAV, AVI and report. Report-state.json contains the identity,
frame hashes, measured per-process time/RSS for evaluated frames, and
actual evaluation counts (CLIP is re-encoded for each independent frame;
unlike in-process batch mode). Hashes are integrity checks, not signatures.
No claims of semantic quality, cross-machine reproducibility or speedup
until measured.

Offline gate: python3 tests/sd15_sequence_resume_check.py bin/nex-darwin-arm64
(simulated renderer failure, unchanged prefix, retry, exact reuse,
changed identity, altered committed PNG, missing/wrong-sized frame,
and no-weight AVI finalization). Synthetic test PNGs do not constitute
neural-render evidence.


### Profile an actual frame before changing the compute backend

Physical M4 recovery was reported at 77d9994: 757 and 798 seconds per
completed 64px render, 98.9 and 115.7 MiB peak process RSS. Raw artifacts
were not attached; see the owner-reported PR comment 7642920401.
Do not infer system-wide memory or compute/I/O fractions from RSS.

Mode 5 of creator_sd15_transition.nex renders the same single frame
as mode 0, with an opt-in timing stream preceding the unchanged manifest.
It measures CLIP encoding, U-Net source open, 32 stage intervals per
denoiser pass, DDIM updates, TAESD decode and PNG export. The U-Net stage
intervals include range reads, activation work, validation and timing/
trace overhead. They are not pure kernel timings. CFG evaluates negative
then positive; guidance 0/1 evaluates only one context. Cached paths
retain their existing cache semantics. No default dispatch changes.

Run the weight-free sampler and profile grammar checks, then collect a
real profile on the same hardware and job as the baseline:

```sh
python3 tests/sd_sampler_check.py bin/nex-darwin-arm64
python3 tests/sd15_render_profile_check.py
python3 tests/sd15_render_profile.py --nex bin/nex-darwin-arm64 \
  --clip "$CLIP" --unet "$UNET" --decoder "$DECODER" \
  --job "$JOB" --out "$PROFILE_OUT" --frame 0
```

Use a new output directory and trusted immutable local weights. The
driver retains the live log, source/binary/weight identities, stage
ranking, PNG and report. On timeout it preserves a partial log and
failure status, never a passing result. Optional --baseline-png checks
decoded RGB equality to a caller-supplied matching unprofiled output;
the caller must establish that image's provenance. The profile
instrumentation changes elapsed time; compare candidates with the same
instrumentation, job, hardware and repeated isolated A/B runs.
Focus subsequent optimizations on measured dominant stages, then run
full trajectory and RGB parity. No GPU acceleration or speedup claimed.


### Persistent cross-attention context within a batch (experimental)

Optional job field kv_across_frames=1 requires a positive kv_cache_bytes
budget (maximum 64 MiB logical FP64 K/V payload). The context cache
previously survived individual DDIM steps but was rebuilt for each
distinct frame. This route retains those immutable text projections
through the complete in-process batch (mode 3), without retaining
latent-dependent self-attention, altering attention math, or skipping
any required U-Net denoising call. Context, source, configuration and
weights must remain fixed for the batch; the plans are private to that
invocation and must never be passed between unrelated jobs.

Manifest fields planned_kv_bytes and planned_kv_pairs are the retained
logical payload and selected layer/context pairs. For E evaluated frames
and P selected pairs, the additional avoided K/V projections compared
with per-frame caching are (E-1)*P pairs, independent of DDIM step
count. The sampler checks real populated slots and the batch checks
the expected occupancy before each evaluated frame. With 77 positive
tokens and guidance 1, all 16 layers fit in 15,375,360 bytes; a five
distinct-frame batch avoids 64 additional pairs (128 K or V projection
operations), not 64 U-Net calls. These are exact planned counts, not
wall-time or RSS predictions. A full dual-context cache with two 77-token
contexts requires 30,750,720 logical bytes. Default behavior unchanged.

The existing real-weight batch harness accepts --kv-cache-bytes 67108864
and --kv-across-frames; use --phase full to compare every decoded RGB
against fresh independent single-frame runs. Compare otherwise identical
jobs with the same nonzero budget, with and without --kv-across-frames,
to isolate the effect; use multiple fresh-process alternating pairs.
The durable independent-frame driver rejects the flag because it does
not persist K/V projections across process boundaries. Single-frame
mode only reports the hypothetical complete-batch count. No GPU
speedup or quality claim. Offline fixtures cover 3 context routes,
two distinct latents, exact equality and ledger counts plus 18
preflight manifests and 3 refusals.

The profiler audit found matching preflight/final manifests could both
misstate the number of U-Net calls. The parser now reconciles the count
with the measured 32-stage records and requested step/CFG route.


### Session-local shared linear backend (experimental)

Set linear_policy=1 in sd15-transition.json to select the NEX shared
activation-tile projection kernel for all SD U-Net linear and 1x1
operators, including timestep/residual projections, self/cross attention
and GEGLU. The convolution, CLIP, attention reduction, scheduler and
decoder routes remain unchanged. Default or explicit zero selects the
established reference. The policy is bound to the private validated
model session, not global mutable state. No precision or tolerance
change; the same per-output ascending reduction and bias placement
are retained. The selected row partition may differ for tail blocks.
The policy is in the manifest and durable job identity, so a resume
cannot silently change it. Single frames, batch and profiler all use
the same route.

Earlier original-weight Linux operator measurements at 0d6e987 reported
1.9374x and 1.3909x median operator interval ratios for two shared
projection shapes; process wall ratios were only 1.0770x and 1.0500x.
Other kernel candidates were slower. These measurements motivate the
experiment, not a whole-U-Net or M4 acceleration claim.

New synthetic gates compare full U-Net traces and final epsilon
against the original reference and complete DDIM trajectories at
CFG 0/1/2, with exact serialized output. Existing independent numerical
tolerances remain unchanged. Transition preflight validates the policy
for both supported sides and rejects unknown policy values.

For actual M4 performance, run the matched end-to-end harness on a
clean exact checkout with the same previously verified weights and job:

```sh
python3 tests/sd_unet_check.py bin/nex-darwin-arm64
python3 tests/sd_sampler_check.py bin/nex-darwin-arm64
python3 tests/sd15_linear_render_ab_check.py
python3 tests/sd15_linear_render_ab.py --nex bin/nex-darwin-arm64 \
  --clip "$CLIP" --unet "$UNET" --decoder "$DECODER" \
  --job "$JOB" --out "$AB_OUT" --frame 0 --pairs 1
```

The harness changes only linear_policy, runs both actual frame
profiles, verifies exact decoded RGB, compares source/binary/weight/
platform/job identity, and stores stage breakdowns and paired wall/
U-Net ratios. One pair is exploratory, no separate warmup; use three
or more alternating pairs under isolated load before deciding whether
to promote the route. Do not claim full original-weight independent
FP64 parity from a two-backend comparison. Retain existing original
oracle gates, and do not change default dispatch until parity and
performance are measured. This is CPU/reference-kernel work, not
Metal integration.


### Bounded packed-weight residency (experimental)

The optional transition job field `weight_cache_bytes` (integer
0..268435456) controls an in-process cache of immutable packed FP64
U-Net weight blocks. Zero/absent retains the no-residency route.
Linear OI blocks are packed as IO, and 3x3 OIHW convolution blocks as
OHWI, using the same indexing and arithmetic as the reference. Cache
hits avoid checkpoint range reads, dtype decoding and layout conversion
for the retained blocks. They do not skip denoising or change precision.

The cache belongs to one immutable validated checkpoint session and
works with either linear policy. Admission is deterministic first-fit,
up to 512 blocks and the configured logical payload budget. Nonfitting
blocks are read and packed normally; there is no eviction or preloading.
Keys include tensor name, element offset, block dimensions and packing
kind. This is not a complete model cache or an optimal replacement
policy. Treat the checkpoint as immutable throughout the run; file-size
checks are not cryptographic verification of modifications. Cache
metadata, VM overhead, temporary allocations and OS file cache are
outside the FP64 payload budget. The option is compatible with the
durable frame driver but each new process starts cold.

In profiled single-frame mode the `WEIGHT_CACHE` record contains:
entry count, logical retained bytes, actual hits, actual misses, and
source bytes avoided (based on checkpoint dtype). The last value is
application-level range reads avoided, NOT measured physical SSD
traffic. A 256 MiB logical FP64 cache can hold at most 64 MiB of FP16
payload (before metadata, fragmentation and the block-count cap).
No RAM, wall-time, or GPU acceleration claim is made without benchmarks.

The existing A/B harness also supports isolating this option:
```sh
python3 tests/sd15_linear_render_ab.py --nex bin/nex-darwin-arm64 \
  --clip "$CLIP" --unet "$UNET" --decoder "$DECODER" \
  --job "$JOB" --out "$CACHE_AB_OUT" --frame 0 --pairs 1 \
  --weight-cache-bytes 268435456
```
The original job must disable the weight cache; the linear policy and
every other setting remain fixed. Both routes must produce exactly
equal decoded RGB. The candidate report contains actual cache counters,
plus stage and wall timings. One pair is exploratory. Compare repeated
isolated alternating pairs, peak memory separately, and zero/low/high
budgets before promoting any default. Start with the existing 64px
fixture. The focused synthetic tests verify exact block packing,
budget rejection, session isolation, full U-Net output equality for both
linear routes, and profiler accounting; they do not establish performance
or original-weight parity.


### Per-render resident-memory evidence

The profile report schema is now nex-render-profile/2. In addition to
the existing NEX timing trace and logical cache counters, the Python
test driver uses POSIX wait4 for the direct NEX subprocess, including
timeout and nonzero exit results. Linux ru_maxrss is converted from KiB
to bytes; Darwin already reports bytes. The report includes
peak_rss_bytes and peak_rss_scope=direct-render-process/wait4.
This is neither system-wide unified-memory usage nor a measurement of
descendant processes, Metal allocations, Python memory or physical SSD
traffic. The OS high-water measure may include inherited resident pages.

The paired benchmark requires v2 reports on both sides, exact job and
source provenance and equal decoded RGB. Wall and U-Net ratios are
reference/candidate (higher favors candidate); RSS ratio is
candidate/reference (lower favors candidate); RSS delta is candidate
minus reference in bytes. The logical residency cap remains distinct
from process RSS. Do not compare v1 reports as if missing RSS were zero.
The subprocess test exercises real allocation with touched pages,
nonzero exit, timeout, log preservation and unit conversion without
model checkpoints. No inference math or default dispatch is changed.

Stage 1 has been merged through #56. Stage 2 remains pinned to
77d9994 on stabilization/image-foundation-02 while conformance finishes.
The profile changes are confined to the research branch, not that
frozen integration candidate.


### Audited real-weight video batches and matched cross-frame KV A/B

Mode 6 runs the same batch renderer as mode 3 and emits
NEX-BATCH-AUDIT/1, a FRAME record after every written PNG (index,
evaluated flag, actual preexisting occupied K/V pairs, actual filled
pairs after evaluation), TOTAL evaluated count and extra avoided pairs,
then the unchanged preflight manifest. Skipped identical crops emit
zero counters. The runtime checks the observed prior occupancy and
total against the selected cache plans. These counts describe reused
projection pairs, not skipped denoising calls. Mode 3 retains its
manifest-only output. No new temporal model or output-quality claim.

From a clean exact checkout, use the pinned local weights. Compare
identical three-frame jobs with the same positive per-frame cache
budget; vary only cross-frame reuse. The following uses distinct
Gaussian bridge latents and default 64px, two-step guidance 1:

```sh
python3 tests/sd15_transition_render.py --nex "$NEX" --clip "$CLIP" \
  --unet "$UNET" --decoder "$DECODER" --out "$REF_OUT" \
  --phase batch --audit-batch --kv-cache-bytes 67108864
python3 tests/sd15_transition_render.py --nex "$NEX" --clip "$CLIP" \
  --unet "$UNET" --decoder "$DECODER" --out "$OPT_OUT" \
  --phase batch --audit-batch --kv-cache-bytes 67108864 --kv-across-frames
python3 tests/sd15_batch_kv_ab.py --reference "$REF_OUT" \
  --candidate "$OPT_OUT" --report "$PAIR_REPORT"
```

The audited process log is kept even on timeout or runtime failure,
with per-process RSS and wall time. Partial log visibility depends
on runtime stdout buffering; incomplete logs are not certified.
The A/B comparator requires matched source, executable, weights,
job and platform; validates observed per-frame pair counters,
requires exact decoded RGB across all frames, verifies stored PNG
and AVI hashes, and reports wall ratio and RSS ratio/delta. The
existing sequence harness validates WAV and AVI packet layout.
One pair is exploratory; repeat on an isolated machine with
alternating order. Use phase full on both sides for independent
fresh single-frame RGB comparisons as well. Neither comparison
replaces the independent pretrained model numerical oracle.
No new benchmark results are claimed until actual media exist.

Offline tests: sd15_batch_audit_check.py (5 crop plans, 4 valid
ledgers, 24 invalid records) and sd15_batch_kv_ab_check.py (one
valid matched report and twelve refusals). The frozen integration
candidate 77d9994 is unchanged; this is research-only instrumentation.


#### Retained batch evidence

The audited sequence report now records the SHA-256 of its raw batch
stdout and WAV. Both generation and the A/B comparator reconcile the
identity, exact job JSON, timing records, original audit stream, and
retained media before claiming a successful comparison. Reject JSON
duplicates, nonfinite constants and boolean/numeric aliases. Recheck
silent stereo PCM sample counts and AVI RIFF/movi packet framing,
including JPEG SOI/EOI markers and zero PCM payload. Existing decoded
PNG equality and frame hash checks are still mandatory in the A/B
comparator. This validates evidence consistency, not authenticity
against an adversary who rewrites all evidence, JPEG pixel equality
or independent pretrained-model arithmetic. The offline structural
fixture uses marker-only JPEG packets; it is not generated video.
The new regression is `python3 tests/sd15_batch_evidence_check.py`.
