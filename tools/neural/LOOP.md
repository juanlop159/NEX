# Assistant requests, protected regions and pose review

Experimental source on top of [the portable worker](PORTABLE.md).
Use a trusted checkout and freshly built hosted executable. All renders
start from text and seeded noise. There is no photo, mask or identity input.

## Reuse the recipe instead of retransmitting it

An assistant with this checkout can send just one of the following JSON
requests. Templates and their defaults belong to this revision.

```json
{"image":"open","set":{"seed":17}}
```

```json
{"video":"edit","set":{"scenes.0.clips.2.text":"NEX","scenes.0.clips.3.text":"STUDY 02","scenes.0.clips.0.seed":211}}
```

The first names a file stem in tools/neural/jobs. The second names the
bundled editable motion design. The optional set object replaces existing
scalar fields at dotted paths, with zero-based array indices. It cannot
add assets, change clip types, supply scripts or load an arbitrary file.
For new jobs, start with the closest template and specify the actual text
and parameters. Review expanded defaults before paying for any compute.

```sh
python3 tools/brief.py --request examples/brief/hand.json --out output/inspect
python3 tools/brief.py --request examples/brief/retry.json --out output/photo \
  --render --nex "$NEX" --backend cpu --weights "$NEX_WEIGHTS"
python3 tools/brief.py --request examples/brief/video.json --out output/title \
  --render --nex "$NEX"
```

Set NEX to the executable and NEX_WEIGHTS to verified local assets.
The image path requires NumPy, also when expanding without rendering.
The video example uses STUDIO composition, 48 frames at 12 fps. It
does not synthesize learned motion. Standard output is a short manifest.
Use local job.json or edit.json and worker.log for details. A failed
render may leave diagnostics. Always rerun in a new directory.

`python3 tests/brief_check.py --tokens` uses optional tiktoken and may
fetch its public vocabulary. With o200k_base, minified JSON payloads for
hand, retry and video measured 81→29, 114→11 and 345→48 tokens respectively.
The test compares the expanded objects with independently constructed
full requests. These numbers exclude template provisioning, instructions,
tool envelopes, reasoning, outputs, image tokens and inference cost.
There is no guaranteed savings for a different tokenizer, a first use
without a template, or actual provider billing.

## Keep an area fixed

The optional image field `protect` holds up to eight [left,top,width,height]
rectangles in output pixels. See [portrait-lock](jobs/portrait-lock.json).
The NEX kernel computes a smooth 12-pixel transition outside the union.
The worker reintroduces the original latent at each next noise level,
including the clean prediction history. NEX preserves the exact original
RGB inside each rectangle when composing the final regional alternative.
The review tool fails if even one protected pixel changes. If a base
face is wrong, locking those pixels retains the defect. This is spatial
preservation within one shot, not identity recognition across shots.

## Search for a clearly spread hand

On macOS with the Apple SDK, Pillow and the dependencies above, build
the optional local Vision observer. The underlying worker does not depend
on Vision. The detector can report no hands or several hands, and can
hallucinate hidden joints. Supply only trusted local NEX and observer
executables.

```sh
swiftc tools/neural/landmarks.swift -o bin/neural-landmarks
python3 tools/neural/pose.py --backend metal --nex "$NEX" --weights "$NEX_WEIGHTS" \
  --job tools/neural/jobs/high-five.json --landmarks bin/neural-landmarks \
  --seeds 17 529 318 1050 --out output/open-study
```

The loop evaluates up to four distinct seeds. It stops at the first
candidate for manual review or returns no-match. All trials remain in
the output directory. It checks confidence for 21 points, segment lengths,
extension, finger order, cropping and tip spacing. A second check samples
colour contrast between adjacent fingers on a plain contrasting background.
These heuristics target one spread hand only. They do not validate the
requested side, nail shape, anatomy in general or identity. The high-five
trial passed the geometric checks but showed the back of a hand instead
of a palm. A rejected trial must never be described as a success.

## Linux verification

The full CPU workflow runs a pinned SD 1.5 and TAESD job on a GitHub
Linux worker with an ephemeral environment. It is separate from local
Docker tests. It fetches about 2.22 GB from the publishers under the
[separate model terms](README.md#prepare-the-worker) and keeps only the
generated outputs and diagnostics. The public job takes no user assets.
It runs only on changes to its workflow file on beta/neural-loop or
manual dispatch. Verify the recorded commit and inspect the images
before accepting a run. Do not infer successful inference from queuing.

For local checks, run tests/brief_check.py, tests/neural_lock_check.py
with the path to NEX, tests/neural_worker_check.py, and the existing
sampler, decoder and regional checks. The geometry and contrast rules
are exploratory. Use unseen prompts to evaluate generalization.

[Local study with successes and failures](loop-study/README.md).

[Generated face locks, texture transfer and small batches](contour-study/README.md)
include runnable examples and a seven-digit failure case.

[Short motion jobs](MOTION.md) use the motion key, a two-pose scene or
a bounded latent joint. They keep generated frame receipts and reuse
the same compact request interface.
