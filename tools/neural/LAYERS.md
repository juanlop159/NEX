# Direct a short neural shot or render a 2x still

Work from this source beta on a trusted worker with a recent build of
NEX. A chat assistant needs access to a shell, artifact storage and the
[worker dependencies and licensed weights](PORTABLE.md). A device with
only the chat interface can send a brief to such a worker. This repo does
not grant access to any provider's GPUs or include a hosted endpoint.

## Quick start for an assistant

From the repository root, set NEX to the full path of the built executable
and NEX_WEIGHTS to the verified model directory. Use fresh output paths.
The examples below use Apple Silicon. For Linux, set BACKEND=cpu and
export NEX_CPU_WEIGHTS=stream. The smaller CPU fixtures use harbour-cpu
and helmet-cpu with restart 4. They test execution at low cost.

```sh
sh build.sh
export NEX="$PWD/bin/nex-darwin-arm64"
export NEX_WEIGHTS="$HOME/nex-sd15-pesos"
export BACKEND=metal
python3 -B tools/brief.py --request examples/brief/harbour.json --out output/plan
cat output/plan/job.json
python3 -B tools/brief.py --request examples/brief/harbour.json --out output/sea \
  --render --inbetween --nex "$NEX" --weights "$NEX_WEIGHTS" --backend "$BACKEND"
python3 -B tools/brief.py --request examples/brief/helmet.json --out output/portrait \
  --render --mosaic 11 --nex "$NEX" --weights "$NEX_WEIGHTS" --backend "$BACKEND"
```

Inspect the original frames and silent AVI in `sea/render` alongside
`sea/double`. In `portrait`, compare `render/base.png`, the unrestricted
neural pass `render/image.png` and `checked/consistent.png`. Return the
images and quality.json to the requester. A small prompt can save input
tokens when a worker already has the matching preset and commit. Requests
do not change model inference cost on their own.

## Editing a shot

```json
{"motion":"harbour","set":{"layers.fields.3.wave":3,"layers.fields.3.move.0":12}}
```

Try [nectar](motions/nectar.json) for periodic motion or [approach](motions/approach.json)
for a camera push. Inspect and adjust coordinates whenever you change the
prompt or seed. Masks refer to screen coordinates, without object detection.
Direct jobs also work with motion.py. Keep prompts in printable ASCII and
within the existing 256-character input limit.

Each field has a box [left, top, right, bottom] in output pixels. Touching
the canvas edge disables fading on that side. Feather is the inward ramp
in pixels. Pivot and move are [x,y]. Positive degrees rotate clockwise.
Zoom is percentage growth about the pivot. Wave is vertical amplitude in
pixels. Cycles zero uses the eased trajectory, while 1–3 request periodic
motion with at least four samples per cycle. The travelling wave uses at
least one cycle. Later layers blend over earlier fields, so a zero-motion
layer can protect the tower. Up to eight fields are supported per job.

NEX computes an inverse map and a local denoising mask on the latent grid.
Before diffusion, both triangles of each cell must keep positive orientation.
Decrease displacement or widen the ramp if a field folds. The receipt
counts samples outside the latent image, which use constant edge extension.
Prefer zero outside. The first frame uses full SD inference. For each
subsequent frame the host projects the same clean anchor once, restarts
the solver, refines active regions and guides decoder features. This is
a bounded control for small movements. The map supplies no hidden surfaces,
physics simulation or guarantee of correct anatomy.

## Double the sampling rate without repeating diffusion

```sh
python3 -B tools/neural/inbetween.py --nex "$NEX" \
  --source tools/neural/temporal-study/harbour --out output/double
python3 -B tests/neural_layers_check.py "$NEX"
python3 -B tests/neural_temporal_evidence.py "$NEX"
```

Use one uninterrupted shot. The reader checks dimensions and each PNG
against its receipt. Checksums alone cannot authenticate the producer.
Originals stay byte-identical at even positions. The odd positions are
estimates. Output uses 2N−1 samples at twice the rate. Timestamps up to
the last original are exact. Playback ends half an input frame earlier
because there is no invented extra endpoint. The AVI has silent PCM.

NumPy estimates a symmetric half-displacement field at several scales.
In each 8×8 cell, NEX evaluates a 10-input, 12-hidden-unit ReLU network
with three softmax weights. Those weights mix a direct average with
coarse and fine registrations. This 171-parameter model estimates
confidence. It cannot invent future frames or reconstruct hidden objects.
Training uses generated textures and silhouettes only. Inference requires
NumPy and Pillow. The SD checkpoints and PyTorch are unnecessary for
replay. The optional CPU training script needs PyTorch.

```sh
python3 -B tools/neural/train_fusion.py --out output/fusion-rebuilt.json
cmp tools/neural/fusion.json output/fusion-rebuilt.json
```

Use the [recorded training environment](temporal-study/train-v2.log)
for a byte comparison. Different PyTorch builds can change the result.

## A 2x still from one prompt

Use helmet or hummingbird with restart 11, or lighthouse with restart
10. Plain jobs without regional passes are supported. The base dimensions
are multiples of 64 between 256 and 640. Each window adds 64 pixels to
each base dimension and must fit the existing 393216-pixel budget.
Use a late restart with 2–12 steps remaining and sigma at most 1.2.

The NEX program lifts the latent with cubic sampling and one global noise
draw. Four overlapping windows read the same old state each step. NEX
partition weights blend both solver histories and decoded pixels across
the 128-pixel overlap. The neural pass can introduce false objects,
colours and texture. The consistency check restores the original average
RGB exactly in every 2×2 block. It uses a Lanczos base and transfers up
to ten intensity levels of achromatic, gated neural detail per pixel.
This deliberately restricts detail. It cannot repair errors in the base
or establish increased optical resolution.

To repeat just the check, use a fresh destination.

```sh
python3 -B tools/neural/consistency.py --folder output/portrait/render --out output/recheck
```
