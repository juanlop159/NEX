# ORBIT · program a shot with NEX

[ORBIT](../examples/creator/vision-orbit.nex) renders a kinetic sculpture,
a moving camera, reflective water and a stereo score. A single RGB plate
supplies the distant landscape, environment lighting and reflections.
The included [lake job](../examples/creator/vision-lake.json) makes that plate
with [NEX Vision](VISION.md). Replacing the plate does not require inference.

## First shot

Use Python 3.11+ and Go from the repository root. On Apple Silicon build
the optional host once. Keep the checkout fixed through all restarts.
The plan command works without weights or a compiled host.

~~~sh
export NEX_NO_UPDATE=1
sh build_vision.sh
JOB=examples/creator/vision-orbit.json
PROGRAM=examples/creator/vision-orbit.nex
python3 -B tools/vision_film.py plan "$JOB"
~~~

Supply a non-interlaced 8-bit RGB PNG up to 2048 by 2048 pixels and 16 MiB.
To generate the example plate yourself, set WEIGHTS and TOKENIZER as described
in [Vision](VISION.md#local-assets), then run the following once.

~~~sh
python3 -B tools/vision.py render examples/creator/vision-lake.json \
  --weights "$WEIGHTS" --tokenizer "$TOKENIZER" --out output/lake --audit
PLATE=output/lake/sd15.png
~~~

Choose an unused directory. The first command saves audio and one full
frame. Inspect frame_000.png before spending time on the rest of the shot.

~~~sh
python3 -B tools/vision_film.py render "$JOB" --program "$PROGRAM" \
  --plate "$PLATE" --out output/orbit --max-frames 1
python3 -B tools/vision_film.py render "$JOB" --program "$PROGRAM" \
  --plate "$PLATE" --out output/orbit --resume
~~~

The output contains numbered lossless PNGs, stereo resonance.wav, film.avi
(MJPEG quality 92 with PCM), input.json, result.json, per-item hash records
and attempt logs with exit status, time and process peak RSS. Rerun the
second command to verify a finished result. An optional H.264 viewing copy
can be made directly from the lossless frames with a local ffmpeg.

~~~sh
ffmpeg -n -framerate 24 -i output/orbit/frame_%03d.png -i output/orbit/resonance.wav \
  -vf 'scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p' \
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  -c:v libx264 -crf 15 -preset slow -c:a aac -b:a 256k -movflags +faststart orbit.mp4
~~~

## Directing the shot

Copy [the complete job](../examples/creator/vision-orbit.json) for each
variation. All fields are required exactly once. Use a new output path after
changing any bytes, even whitespace. Try 320 by 180, samples 1 and
shutter_samples 1 for a fast blocking pass. Leave frames and fps unchanged
to keep musical time. Use the job fps for the viewing copy.

| Control | Meaning in ORBIT |
|---|---|
| orbit, push | Scale horizontal camera travel and forward motion independently. Zero locks that axis. Negative values reverse travel |
| horizon, sky_angle | Vertical plate coordinate at level gaze (0–1), angular width of the plate in degrees (1–180) |
| exposure, light | Camera gain and power of the central emitter. The five-note pulse follows the frame clock |
| waves, aperture | Strength of the water normal field (0–1) and lens radius in world units. Use multiple camera samples for defocus |
| samples, bounces | 1–64 camera rays per pixel, 0–8 secondary segments per ray |
| shutter_samples | 1–5 subframes over a centered half-frame shutter. Grain is added once after compositing |
| seed | Integer 1–2147483646 driving procedural surface detail, motes and grain |

Use the [scene library](../lib/vision_scene.nex) to replace the sculpture or
choreography. Copy the program inside the repository. Only execute trusted
programs. The driver runs it in a private working directory containing
film.json and plate.png. Arguments -1 0 produce resonance.wav and print SOUND.
Arguments start end emit frame_NNN.png and print FRAME followed by its
zero-based index for each frame in the half-open interval. Keep frames pure
functions of time so a restart needs no warm-up.

- The right-handed camera looks from eye to aim, with +Y up, vertical
  field of view and roll in degrees. v3_spin uses radians. v3_map uses turns.
- Materials use packed RGB, metal fraction, roughness, emission gain, glass
  index (spheres only) and wave strength (planes only). v3_ring takes outer
  radius, inner radius and half-height. Components can share an object ID.
- v3_hit reports ID, world distance and shading normal. v3_render produces
  RGB, bright pass, radial distance and IDs. Request auxiliary passes with
  v3_sample's last argument set to 1. They describe the first camera sample.
  Zero means background. v3_points tests particles against the distance pass.
- Limit scenes to 128 shapes, 8 lights and 8192 motes. Plan estimates
  ORBIT's 30 shapes and 4 lights. The host checks actual per-call work.

## Limits and recovery

For this job 144 frames at 24 fps are six seconds, with 288000 stereo sample
frames at 48 kHz. Plan reports primary rays and raw RGB bytes. Disk use
depends on PNG and JPEG compression. Reserve space for frames, temporary
files and the movie. The native AVI muxer caps media at 128 MiB. If encoding
fails the committed PNGs and WAV remain available. The driver accepts 2–3600
frames, up to 60 seconds, and 1–60 fps dividing 48000 exactly.

Read JSON lines on stdout. A planned pause returns 0 with event paused.
SIGINT or SIGTERM returns 130 on interruption. Resume with the identical
job, host, Git commit, NEX sources and plate. The directory lock excludes
concurrent writers. The driver checks the linked sequence from the audio
through every committed PNG. It can adopt one orphan payload only after
reproducing it exactly. A completed result returns verified_existing.
Keep the original job and plate. Receipt hashes detect accidental changes
and do not authenticate an untrusted directory.

The host traces analytic primitives on CPU. Glass transmits direct light
without caustics and uses the environment for a second reflection lobe.
Water uses animated shading normals on a plane. Highlights, point glow
and shutter compositing are approximations. The 512 by 384 sky remains
a distant angular texture, so it has no translational parallax. Motion
and occlusion of the foreground are computed afresh in 3D for every sample.

## Verification

~~~sh
go test -race -tags nexvision -run TestVisionScene ./cmd/nex
bin/nex-vision-darwin-arm64 run tests/image_external/vision_scene.nex
python3 -B tests/vision_film_check.py
python3 -B tests/vision_film_check.py --plate "$PLATE" --out output/orbit-check
~~~

The last test terminates an actual render, resumes at the next frame,
compares every PNG, the WAV and AVI against a continuous run, and checks
identity changes, interrupted writes and corrupt output. Timings and hashes
are specific to the build and host.
