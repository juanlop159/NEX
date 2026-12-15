# NEX Creator Alpha — local first-user workflow

**Source candidate only.** This branch is built on the #66 Vision research
host, not the published NEX release, and is not a production AI video model.
The underlying NEX graph uses the pinned Stable Diffusion 1.5 weights, CLIP
tokenizer/encoder and TAESD decoder. It runs locally; no external inference
API or Python ML package is required. Host orchestration uses Python 3.11+;
the optional host uses Go at build time and Apple CPU Accelerate. Neither
Metal acceleration nor a Go-free accelerated build is claimed. For the optional
portable Linux/Apple Silicon reference host, see [VISION_PORTABLE.md](VISION_PORTABLE.md).

## 1. Prepare

Use a reviewed checkout of this branch on an Apple Silicon Mac with Go,
Xcode command-line tools and Python 3.11+. Build with:

    sh build_vision.sh

Follow [VISION.md](VISION.md#local-assets) to obtain and verify the exact
three weight files and two tokenizer files, under their respective licenses.
No weights are bundled or automatically downloaded. Store the files in trusted
local directories, optionally on an external SSD; use paths without spaces
for the older bootstrap when applicable. Set WEIGHTS and TOKENIZER to their
absolute directories. Keep the same checkout and binary for an entire project.

## 2. Create and plan

Copy examples/creator/alpha-rain.json or alpha-portrait.json to a new JSON file.
Edit the prompt, negative prompt, preset and one to four distinct seeds.
Prompt text must use the current supported ASCII tokenizer subset, at most
256 bytes per field; the tokenization probe also rejects token overflow.

| Preset | Image dimensions | DDIM steps |
|---|---|---|
| smoke (integration only) | 64x64 | 2 |
| draft | 256x256 | 12 |
| square | 512x512 | 24 |
| portrait | 384x512 | 24 |
| landscape | 512x384 | 24 |

These presets are initial engineering choices, not calibrated quality or
latency guarantees. The guidance is 7.5 for all four.

    python3 -B tools/creator_alpha.py plan examples/creator/alpha-rain.json
    python3 -B tools/creator_alpha_probe.py examples/creator/alpha-rain.json --weights "$WEIGHTS" --tokenizer "$TOKENIZER"

Plan is weight-free. Probe checks exact asset hashes, records actual byte
sizes, source/binary identity and tokenizes the common prompt through NEX;
it performs no denoising. It also reports actual Vision primitive availability;
asset/tokenizer success does not imply rendering is supported. Render refuses
an incompatible host before creating an output directory. The probe is not a
performance or visual-quality test.
Neither command uploads anything or starts a render. For a portable host, pass
--nex with its actual executable to probe, render and motion.

## 3. Generate and resume

    python3 -B tools/creator_alpha.py render examples/creator/alpha-rain.json --weights "$WEIGHTS" --tokenizer "$TOKENIZER" --out output/rain --max-steps 1
    python3 -B tools/creator_alpha.py render examples/creator/alpha-rain.json --weights "$WEIGHTS" --tokenizer "$TOKENIZER" --out output/rain --resume
    python3 -B tools/creator_alpha.py status --out output/rain

The initial command commits one denoising step of the first variant; resume
finishes that variant. A further resume renders the second variant. Use
--variants 2 (up to 4) to visit more than one unfinished variant in a single
invocation. --max-steps applies per visited variant, not per gallery.
SIGINT/SIGTERM requests stop; resume from the committed prefix. Each variant
has its own Vision identity and SHA-256 chain. A gallery-wide runtime policy
binds all variants to the same executable, source, assets and audit flag.
Completed variants are skipped after offline artifact checks. A new variant
or resumed inference still verifies the actual assets through Vision.
Never edit a project in place: start a new gallery for changed prompt,
dimensions, seed order or parameters.

Inspect image-01/sd15.png, image-02/sd15.png and their result.json records.
To compare results visually in a browser, create an offline review snapshot:

    python3 -B tools/creator_alpha_review.py output/rain

Open the reported review-<hash>.html file in your browser. It contains local
thumbnails, seeds, progress and output links, with no scripts or remote requests.
As rendering progresses, rerun the command to create a new immutable snapshot.
Status checks stored job, token boundaries, prefix and final PNG integrity;
it does not verify live weights, recompute output or assess aesthetics.
An interruption before the initial per-variant identity/job files are fully
written can require a fresh gallery; no destructive auto-repair.
All quality labels remain unverified.

## 4. Turn a selected still into a camera clip

    python3 -B tools/creator_alpha_motion.py output/rain --variant image-01 --preset push-in --seconds 2 --fps 12 --out output/rain-shot

Choose push-in, drift or pull-back; 2 or 4 seconds; 12 or 24 FPS.
The command validates the chosen completed still, snapshots it and calls the
existing NEX camera plane and movie kernels. It stages output in a fresh
temporary sibling directory, validates each RGB PNG, silent stereo WAV,
and AVI packet count/order, then publishes a new directory. It refuses
overwriting an existing clip. A failure in the final directory reservation
can leave an empty directory; choose a new output path. A successful clip
contains clip.avi, source background.png, camera.json, numbered frames,
resonance.wav and motion-result.json. The latter records hashes and explicitly
marks learned_video=false.

**This is not text-to-video or image-to-video neural generation.** Only
camera motion is synthesized from a fixed still. No inferred pose change,
moving subjects, depth estimation, occlusion repair or generated geometry.
AVI is MJPEG/PCM, not MP4. A separate encoder is needed for MP4.

## 5. First-user evidence

The fixed rain and musician projects are starting prompts, not samples
already rendered by this branch. Keep every variant, even if poor, and
record actual wall time/RSS from Vision attempts. Ask the alpha user to
rate prompt adherence, recognizability, anatomy, composition and artifacts
independently from numerical parity. Do not claim comparison to other
models until there are actual outputs and a controlled comparison.

    python3 -B tests/creator_alpha_check.py
    python3 -B tests/creator_alpha_probe_check.py
    python3 -B tests/creator_alpha_review_check.py
    python3 -B tests/creator_alpha_motion_check.py /absolute/path/to/nex

Gallery, probe and review tests use synthetic inference/tokenizer streams
through real Vision file, resume and verification logic. Motion test uses a
synthetic verified RGB still and the actual hosted NEX camera/movie commands.
None tests pretrained image quality.
Physical M4 trial with pinned weights, 24-step gallery, independent visual
inspection and exact-SHA full conformance remain required. No defaults or
existing release changes.
