# NEX short motion experiment

A trusted assistant with NEX, Python, NumPy and the [portable worker
dependencies and verified weights](PORTABLE.md) can render these jobs.
The executor supplies the compute. SD 1.5 and TAESD remain still-image
networks under their own licenses. Every original frame has a generated
latent and a neural decode. A separate [optional midpoint pass](LAYERS.md)
uses learned confidence to combine registered frames. Pose
controls are explicit geometric priors. No source photograph, reference
video or frame interpolation service is used.

## Try it

Use a clean build and fresh output directories. First inspect the full
text, dimensions, per-frame steps and defaults.

```sh
python3 -B tools/brief.py --request examples/brief/guided.json --out output/inspect
python3 -B tools/brief.py --request examples/brief/guided.json --out output/take \
  --render --nex "$NEX" --backend metal --weights "$NEX_WEIGHTS"
```

Read `output/take/render/motion.avi` and the PNGs there. The NEX movie
encoder requires a stereo track, so this preview contains silence. Check
receipt.json for model, sampler, seed, frame and source hashes, time
and memory. The host uses MLX on Metal or PyTorch on CPU. CUDA is
experimental and untested. Never assume a particular assistant can run
the worker or has free compute. An interrupted sequence must be started
again in a fresh directory.

A preset is a revision-specific JSON object under [motions](motions).
To repeat a scene with different endpoints, use a single literal {}
slot in the scene and exactly two phrases.

```json
{"motion":"turn","scene":"studio portrait of an adult violinist, {}, blue background","poses":["looking ahead","turning to the left"]}
```

The two expansions are subject to the existing printable ASCII, 256-byte
and tokenizer limits. Existing scalar edits and a single bounded `vary`
sweep work as in [Loop](LOOP.md). Changing a seed or the framing can
move the subject away from a joint. Inspect the base before reusing
pixel coordinates. A request changing angles can look like
`{"motion":"guided","set":{"joint.degrees":-8}}`.

## Motion paths

- Prompt tracks share initial noise. NEX evaluates a smoothstep timeline,
  a strength schedule and separate DPM++ histories. The temporary host
  blends endpoint CLIP contexts and optionally shares previous and
  first-frame self-attention keys and values across nine upsampling
  blocks at the same denoising step. Spatial sharing can suppress
  movement. The moments option transfers channel statistics instead.
  Negative and positive guidance rows remain separate. The two endpoint
  descriptions cannot guarantee a requested pose.
- Joint tracks set share to zero. The first frame starts from noise.
  NEX maps a portion of the four-channel latent about a pivot at output
  pixel coordinates. Positive angles are clockwise. A smooth radial
  boundary and a lower falloff limit the map. Each later pose restarts
  from this prior at the selected noise level with a reset solver history.
  NEX keeps calculating diffusion steps, the host blends the prescribed
  prior back during denoising. Joint coordinates and reach are manual.
  This 2D path has no skeleton or depth buffer.
- Joint features optionally blend the first frame's half-resolution
  TAESD activation map with each subsequent activation before the last
  refinement layers. The NEX motion field guides sampling. This is
  neural feature reuse with geometric guidance. It can preserve errors,
  bend the background, blur eyes or cause ghost edges. Do not use
  an appearance score as proof of personal identity.
- Bounds are 2–16 frames, 4–30 steps, at most 64 million pixel-steps
  per job and 1–24 fps dividing 48 kHz. Joint travel is capped at 25°.
  Text, pose and frame count stay editable. No profile turn has passed
  in the current study.

## Profile experiment

See the [controlled comparison and failures](profile-study/README.md).
For a head turn, replace guided.json above with pivot.json. The input
`{"motion":"pivot"}` selects the single-source beta. Use left-turn.json
for the exact same prompts without geometric guidance. Inspect frame
zero first. The pivot and scale were manually fitted to the generated
three-quarter portrait, even though its text asks for a frontal view.
Changing a face, crop or seed can invalidate the fit.

- [head.nex](head.nex) samples 192 segments per horizontal ring of a
  3D cranium with an analytic brow, orbits, nose, cheeks, lips, ears,
  jaw and chin. Orthographic yaw projects each ring. Independent depth
  buffers and surface orientation determine which source sees a point.
  The quarter-resolution map gives two source pixel positions, their
  visibility bits and the target depth plus four. Background depth is
  zero. The model is a generic geometric prior. It estimates neither
  the subject's true bone structure nor expression.
- Single-source mode starts with one fully denoised frame. The host
  extends visible motion to the silhouette, tapers at the back of
  the head, bounds horizontal stretch and uses that field to initialize
  each subsequent latent. A fresh solver history and the corresponding
  text context refine every frame. Visible regions can reuse decoder
  features. The first and last view must share a pivot and scale.
- In the two-source research mode (`profile.json`), both ends are
  generated independently from the same noise. Each interior frame
  resumes from blended noisy solver histories at the same step.
  Projected anchor features influence early refinement and late decoding.
  Subjects can differ and contours can double. Neither method consumes
  previously rendered PNGs or requires an observer during inference.
- Receipt projection entries contain the requested yaw in degrees,
  the SHA-256 of raw NEX output and cell counts in the order neither,
  start only, finish only and both. Counts exclude the background.
  Both bits describe geometric visibility even when the finish view
  has no source texture. Full two-source endpoints have no map.
  Measured yaw is separately recorded in the observer report.

For a custom two-source camera, these are two arrays of pivot x, eye-line
y, frontal interocular scale in pixels and signed yaw in degrees. Negative
yaw turns towards screen left. Values are integers. Scale is 24–192,
yaw is within ±90° and the arc is 1–90°. The restart step is zero-based,
at least 40% into the schedule, with at least two steps remaining.
Views cannot be combined with edits to those same coordinates.

```json
{"motion":"profile","views":[[230,243,97,-40],[285,229,85,-85]]}
```

## Review

On macOS with the Apple SDK and Pillow, compile the optional observer.
Use the absolute path of a trusted executable. Use mode tilt for a
head inclination, turn for a yaw change, or wave for a spread hand.

```sh
swiftc tools/neural/landmarks.swift -o output/landmarks
python3 -B tools/neural/motion_review.py output/take/render --mode tilt \
  --landmarks output/landmarks --compact output/take/review.json
```

The short reply keeps every flag and the full measurements remain on
disk. Require manual review. The checks include missing subjects,
duplicate frames, abrupt changes, unstable yaw, insufficient rotation
and a missed joint target. The minimum travel is 5°. For a joint
the endpoint allowance is the greater of 3° and 25% of the command.
These are experimental diagnostics. Landmarks may be wrong even at
high confidence. The AVI checksum, each PNG and the stored trajectory
are checked separately. A receipt is not a cryptographic signature.

[Visual study and replay commands](motion-study/README.md)

## Surface turns and compact assistant requests

[Evidence and limitations](surface-study/README.md). The `surface` preset
adds local orbital, lip, ear and jaw motion over the head projection.
NEX solves the local field. The host maps each frame into common source
coordinates, uses the inverse preceding field to transport latent and
decoder information, and removes that contribution in hidden areas.
These are geometric correspondences and learned still-image layers.
The single-shot calibration on this branch is manual.

The camera may turn outward from a signed starting angle of 25° to
60° towards a maximum magnitude of 90° on the same side. Enter a
signed pair to retain the existing pivot and scale, or five integers
for x, y, scale, start yaw and end yaw, in that order. Do not combine
turn with views or coordinate edits. For example

```json
{"motion":"surface","turn":[-40,-82]}
```

The surface history scalar is 0–0.5. The relief scalar is 0–1. Compare
`examples/brief/surface.json` (0.25) to `examples/brief/soft-turn.json`
(0.10). Both have observed quality failures. For a low-cost CPU pipeline
check try `examples/brief/surface-cpu.json` (3 frames at 256 × 256).
Its coordinates are illustrative. Visual results depend on the backend.

To send a previously expanded job back to an assistant, use
`python3 -B tools/pack_motion.py --preset surface --job output/take/job.json`.
It tests equivalent forms and prints the shortest by UTF-8 length among
those candidates. The restored compact JSON must match the supplied
job including key order and numeric spelling after parsing. An incompatible
template fails closed. No conversation text, prompt or asset leaves the
process. Actual tokenizer counts are recorded separately.

## Finger flexion and local facial detail

[Results, failed takes and videos](rig-study/README.md) are tied to these
presets and seeds. Start with `examples/brief/bend.json`. It uses the
narrower influence radius that worked better in the open-palm trial.
`index.json` is the wider control and distorts the adjacent finger.

```sh
python3 -B tools/brief.py --request examples/brief/bend.json --out output/bend \
  --render --nex "$NEX" --backend metal --weights "$NEX_WEIGHTS"
python3 -B tools/brief.py --request examples/brief/eyes.json --out output/eyes \
  --render --nex "$NEX" --backend metal --weights "$NEX_WEIGHTS"
```

A guided wrist can carry one `digit`. Choose I, M, R or P for index,
middle, ring or little finger. Supply four integer pixel pairs in
`points` for MCP, PIP, DIP and tip in the initial frame. They must start
extended inside the wrist's rigid region. The name tells the reviewer
which points to check. Changing the name alone never retargets geometry.
Three relative bends (0–50° each, 1–70° total) accumulate along the
chain. Spread is signed (±14°). Radius is 5–24 pixels. The NEX program
projects three fixed-length links through depth. The worker combines
this projection with wrist motion before fresh denoising and TAESD.
No inferred depth, collision solver or automatic retargeting is available.

`eyes.json` starts from the soft turn with `acuity` set to 0.65.
The control requires a surface and accepts a number in (0, 1]. It
adjusts the visible orbital and lip activations before decoder layer
17. Omit it for the original surface pipeline. An increase in local
contrast alone cannot validate identity or a change of pose.

## Paired takes

Use `takes` to change 2–8 motion fields together across 2–4 jobs.
Each column must have the same length. One index produces one job.
Use `vary` for a single column. Both use the existing scalar edit
rules and reject duplicates, conflicting overrides and invalid jobs
before rendering. The manifest links each completed job to its folder.
Every take still pays its own inference cost.

```json
{"motion":"eyes","takes":{"acuity":[0.35,0.43],"head.features":[0.54,0.75]}}
```

```sh
python3 -B tools/brief.py --request examples/brief/eye-takes.json --out output/poses
python3 -B tools/pack_motion.py --preset eyes --job output/poses/1/job.json --job output/poses/2/job.json
```

Packing compares the expanded minified JSON byte for byte. If a
single request cannot represent the supplied jobs, send them separately.
The assistant and executor must share the same preset revision.

## Check a correction

Render the wide control from `index.json` in `output/wide` and the
narrow variant from `bend.json` in `output/bend` with the same runner.
With the observer compiled as above, capture the ordered points for each.

```sh
for take in wide bend; do
  dir="output/$take/render"
  output/landmarks "$dir"/frame_*.png > "$dir/observations.jsonl"
done
python3 -B tools/neural/select_digit.py --nex "$NEX" \
  --control tools/neural/motion-study/palm output/wide/render output/bend/render
```

The selector needs the AVI and PNG files, receipt and trusted observations
for each take. It limits comparisons to the same projected motion, model,
first frame and backend. A one-based review index identifies the unflagged
candidate with the smallest adjacent width change, then tip error. A null
result means none qualified. Inspect the image even if all flags are clear.
For a different seed or prompt generate a matching wrist-only control.

## Five coordinated chains and faster portrait comparisons

The [coordinated motion study](chord-study/README.md) includes original
frames and unmodified rejection decisions. A compatible assistant can
send the following short requests with the same checkout and weights.

```sh
python3 -B tools/brief.py --request examples/brief/fan-right.json --out output/hand \
  --render --backend metal --nex "$NEX" --weights "$NEX_WEIGHTS"
python3 -B tools/brief.py --request examples/brief/stud-short.json --out output/turn \
  --render --share-decode --backend metal --nex "$NEX" --weights "$NEX_WEIGHTS"
```

The hand preset is calibrated to the previously generated open palm.
It accepts five ordered chains T, I, M, R, P with the same fields as
`digit` and a `window` spanning at least 40 percentage points of progress
along the eased wrist trajectory. The thumb uses CMC, MCP, IP and tip.
It is a simplified flexing chain. The worker checks projected segment
clearance at each sampled frame, merges the inverse fields by distance
and samples the anchor once. It does not model grasp, collision between
frames, thumb opposition or a physical skin surface. `wrist-right.json`
is the corresponding control. Run the landmark observer on both clips
before measuring them with `tools/neural/chord_review.py`. This is a
calibrated experiment. Reusing the coordinates on another scene or seed
can give nonsensical results.

The `stud` preset controls attachment of the visible ear and its hanging
detail, plus the background near the disappearing far eyelid. The fields
`pin.ear` and `pin.rim` are decoder activation strengths in [0,1].
All other surface requirements still apply. At present they suit the
seed-74 studio portrait with a stationary camera and a plain background.

```json
{"motion":"stud","takes":[{"pin.ear":0,"pin.rim":0},{"pin.rim":0},{},{"acuity":0.35}]}
```

Each sparse row starts from the same preset and fixed edits. An empty
row uses these defaults. The two-to-four jobs must be distinct and may
change up to eight fields in total. The prior column syntax remains valid.
The packer tries both representations and verifies exact reconstruction.

`--share-decode` requires a batch of pinned surface motions with identical
diffusion inputs. Only `head.features`, `acuity` and the pin controls may
vary. The worker samples once, resets the decoder history for every take
and writes `takes/1/render`, `takes/2/render` and so on. Read the manifest.
The first receipt carries shared cost. Subsequent receipts report their
own rendering time and zero additional U-Net evaluations. The indices,
job JSON and all images are stored separately. No latent cache persists
after exit. Changes to seed, pose, prompt, solver, size, history or time
require independent generation. Omit the flag for those jobs.
