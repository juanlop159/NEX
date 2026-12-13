# Semantic scene renderer — experimental IMAGE / VIDEO

This opt-in NEX program represents a small editable 3D scene with persistent
object IDs, camera-space depth, world-space normals and visibility-checked
backward motion. It is deterministic procedural rendering, not a pretrained
text-to-image or text-to-video model.

## Authoring contract

Copy examples/creator/semantic-scene.json to scene.json in a fresh trusted
working directory. Invoke a compatible hosted NEX runtime:

    nex run /absolute/path/to/NEX/tools/creator_scene.nex -1
    nex run /absolute/path/to/NEX/tools/creator_scene.nex 0
    nex run /absolute/path/to/NEX/tools/creator_scene.nex 2

Modes: -1 validates every frame pose and object state and writes no images;
0 renders all frames; positive N renders only frame N-1. Existing output
files may be overwritten, so use separate job directories.

width/height: integer 8..512; frames: 1..120; fps: 1..60 dividing 48000.
Work admission width*height*frames*(object_count+1)<=2000000 is a logical
budget, not a measured time bound. Camera is [eye_start_xyz_mm,
eye_end_xyz_mm,target_xyz_mm,focal_q1000], ten numbers with fixed look-at
target and world Y up; camera and object translations are linear in frame
time. A degenerate camera is rejected at each requested frame.

objects contains 1..16 rows [id,start_xyz_mm,end_xyz_mm,radius_mm,
linear_rgb_q1000,gloss_q1000]. IDs are unique integers 1..254; floor
is ID 255; sky is ID 0. Coordinates are limited to ±100000 mm, radii
10..20000 mm. ground is [height_mm,linear_rgb_q1000]. light is
[direction_xyz_q1000,intensity_q1000,ambient_q1000]. The key is
directional; hard visibility shadows and a fixed exponent-16 highlight
are evaluated in linear color. Display uses a simple gamma-2 transform,
not a calibrated color space, path tracer or physically based material.

## Frame passes

Each frame emits five RGB8 PNGs:
- frame_NNN.png: shaded beauty.
- id_NNN.png: replicated stable identity in RGB; 0 sky, 255 floor.
- depth_NNN.png: unsigned big-endian RGB24 camera-forward depth in mm,
  rounded and saturated; zero for sky, use ID to distinguish surfaces.
- normal_NNN.png: world-space normal mapped from [-1,1] to [0,255];
  zero for sky.
- motion_NNN.png: current minus previous projected point in quarter
  pixels, encoded as R=128+4*dx, G=128+4*dy, rounded. B=255 indicates
  a valid previous visible surface and in-range vector (±31.75 px).
  Invalid/first-frame pixels are (128,128,0). Previous visibility is
  checked by ray casting the actual translated surface point.

A beauty sequence is compatible with the existing movie frame naming.
The tool itself does not encode a movie or synthesize audio.

## Agent-oriented temporal transport

In a fresh directory provide previous.png (previous color),
previous-id.png, current-id.png and motion.png from matching scene passes.
Run creator_scene_condition.nex -1 for a no-write count report, or 0 to
write transported.png and repair.png. The nearest-neighbor backward
lookup requires valid encoded motion, in-bounds coordinates and equal
nonzero old/current IDs. The repair mask is white for missing coverage,
black for reused samples. This is a conservative conditioning input,
not proof that lighting or texture is unchanged; no holes are hallucinated.
A learned or procedural downstream stage may repair those regions.

## Agent-oriented edits

Provide reference.png, candidate.png, id.png and selection.json containing
an ids array of unique nonzero IDs. creator_scene_edit.nex -1 reports
coverage and 0 emits edited.png and edit-mask.png. The selected visible
pixels are copied from candidate; every other RGB byte is copied exactly
from reference. The mask is white for selected visible pixels.
A candidate can come from NEX procedural or learned code; the tool
does not itself generate a learned candidate. Shadows and reflections
outside the selected ID are intentionally not modified.

## Evidence and limitations

Run tests/semantic_scene_check.py and tests/semantic_scene_edit_check.py
with the executable path. The independent geometric oracle uses
closest-point sphere intersections and separate projection/visibility
code; the stdlib PNG reader validates CRC and decodes filters.

A frozen Linux NEX 0.0.18 runtime executed exact Git blobs for all 13 new
NEX source files and the three Python test files. Three 32x24 frames,
two routes, 4608 pixel locations and 69120 channel values matched the
independent oracle exactly; 15 PNG files matched byte-for-byte across
run and interpret; preview matched the full frame; 14 invalid jobs
were rejected. The second suite passed 503 reused and 265 repair
pixels; 18 selected and 750 exactly preserved pixels; four PNG files
matched across routes, four invalid jobs were rejected. These are
isolated hosted checks, not a clean build or complete CI pass.
Executable SHA256:
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.

Current limits: only spheres, an infinite floor and simple illumination;
no triangle meshes, skeletal animation, ray-traced global illumination,
anti-aliasing, learned synthesis or neural conditioning integration.
No claim of parity with frontier creative services.
