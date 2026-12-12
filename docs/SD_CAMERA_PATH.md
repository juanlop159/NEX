# NEX keyframed latent camera paths

Experimental image-sequence authoring. This controls the initial Gaussian
field shared by independently denoised frames. It is not a 3D camera,
learned temporal denoiser, optical flow estimator or proof of subject
consistency. All motion/noise computations execute in NEX.

## Job contract

Keep the same seed and end_seed, frame count 2..120 and latent_side 8 or
16. Use exactly one motion representation:

- pan: legacy total integer displacement, unchanged.
- camera_path: ordered [frame,dy,dx] keys in integer latent pixels.
- camera_path_q8: ordered [frame,dy,dx] keys in 1/256 latent pixels.
  A coordinate of 128 means half a latent pixel.

Keys start at [0,0,0], end at frames-1, have strictly increasing integer
frame indices, and coordinates within +/- latent_side (times 256 for Q8).
The bounding rectangle includes every crop, even in a held control.
Default camera_ease=0 is piecewise linear; 1 uses cubic smoothstep.
The integer rounding is relative to each segment start, ties away from
zero. Only the requested crop and at most a one-pixel halo are allocated.
Fractional sampling uses a bilinear Gaussian mixture divided by the
L2 norm of its weights; this preserves marginal variance under the
independent standard-normal model, not spatial independence.

reuse_identical=0 evaluates all frames. 1 reuses only consecutive equal
world positions. 2 is an opt-in keyframed mode that reuses any earlier
exactly equal position within the immutable job. Nonadjacent reuse
reads a prior PNG in batch mode; the durable driver copies its committed
canonical source and checks its hash and provenance. It does not skip
inference merely because two images look similar. hold_frame preserves
the full world dimensions and freezes the chosen position.

The manifest exposes the mode, world bounds in pixels, crop origin in
declared units, camera_source_frames and planned evaluation counts.
The frame source ledger is diagnostic, not a new independent neural
parity proof. Existing legacy manifests remain unchanged.

## Author a shot before loading weights

Copy examples/creator/camera-plan.json into a clean directory as
camera-plan.json, then:

```sh
nex run "$NEX_ROOT/tools/creator_camera_plan.nex"
```

Fields: side, frames, units (1 or 256), ease (0 or 1), hold (-1 or
frame index), reuse (0/1/2), keys. The returned frame rows are
[frame, crop_y, crop_x, canonical_source_frame]. This tool accesses
no model weights and generates no images.

Use examples/creator/sd15-transition-keyframes.json or
sd15-transition-subpixel-loop.json as sd15-transition.json in a
fresh render directory with pinned CLIP/U-Net/TAESD assets. Preflight:

```sh
nex run "$NEX_ROOT/tools/creator_sd15_transition.nex" -2 12
```

Existing modes 0/3/5/6 and the durable frame driver use the same
planned motion. The five-frame subpixel-loop example plans two unique
evaluations and three reused frames; at two steps, guidance 1, this
means four U-Net calls instead of ten. This is a static call-count
calculation, not a measured speedup. Audio remains silent PCM.

## Evidence and next gates

The container cannot clone GitHub due DNS failure. The existing Linux
artifact 16617547341 from exact frozen 77d9994 conformance run
48907178484 was downloaded and its included tar SHA-256 checked.
The NEX 0.0.18 executable SHA-256 is
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.
Isolated copies of the new modules were verified against Git blob
hashes, with the artifact's unchanged address_noise and latent_pan
dependencies. Actual hosted run/interpret results:

- integer module: 28 crops, 17,920 values, maximum absolute error
  4.440892098500626e-16 at the initial camera module revision;
- Q8 module: 56 crops, 35,840 values, 16 source ledgers, maximum
  absolute error 8.881784197001252e-16 before the optional easing
  addition; exact Q8 and integer module/probe hashes recorded in PR;
- final weight-free authoring planner: 40 complete manifests, 10
  refusals, actual NEX execution on both hosted paths. Includes
  linear and smoothstep, signed coordinates and stationary controls.

The host-only integer oracle passed 1,734 legacy paths and 128 random
paths at its initial revision. These are focused local checks on the
existing runtime, not a build or full conformance of this branch.
The complete transition renderer, durable recovery, native runtime
coverage and real-weight PNG/AVI evidence still need validation on
the exact final checkout. No new image quality, hardware acceleration
or default-dispatch claim.

Run sh build.sh, test.sh, then focused
tests/sd15_camera_path_check.py, sd15_camera_subpixel_check.py,
sd15_camera_plan_check.py, sd15_sequence_resume_check.py and
sd15_batch_audit_check.py using the appropriate executable.
Use the two module-only checks to isolate camera math from the
renderer. Preserve exact source/binary/weight identities and numerical
tolerances. Do not move ongoing Codex jobs or the frozen main candidate.
