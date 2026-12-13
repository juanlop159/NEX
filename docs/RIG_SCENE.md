# Rigid articulated procedural scenes — experimental

Use examples/creator/rig-scene.json as rig-scene.json in a fresh
working directory. The input is the established procedural mesh job
with an additional rig array. All primitive object start/end positions
and yaw must be zero: the hierarchy is the sole pose authority.
There is one rig row per object, in matching order:

    [id,parent_id,start_xyz_mm,end_xyz_mm,start_yaw_mrad,end_yaw_mrad]

Parent 0 is a root. Otherwise the parent must occur earlier in the
array, preventing cycles. Local translation and yaw interpolate linearly.
Children inherit parent translation and yaw; offsets are rotated into
world space. Coordinates are bounded to ±100 m at each output frame.
The renderer's rigid-surface motion mapping therefore continues to use
the effective world poses, preserving identity, depth and motion
encodings. No skeletal skinning, general 3D rotation, IK, or physical
joint constraints are implemented.

creator_rig_scene.nex accepts -1 preflight, 0 sequence, positive N for
frame N-1. It writes the five established semantic PNGs per frame.
creator_rig_inspect.nex prints all world [x,y,z,yaw] poses.

## Evidence

The three-frame 16x12 example ran on the frozen Linux NEX 0.0.18
host. Four objects, 48 pose values per route; independent Python
composition matched within 5.551115123125783e-17. Fifteen PNGs
byte-identical across run and interpret. Both preflight routes passed.
Ten invalid hierarchy jobs rejected with no PNG: forward parent,
ID mismatch, self-parent, nonzero primitive animation and excessive
local yaw. Actual individual isolated checks performed; registered
full test driver and clean CI not yet run. No changes to default
neural dispatch, existing mesh schema or Codex Vision.
