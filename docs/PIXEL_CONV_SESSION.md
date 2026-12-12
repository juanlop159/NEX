# Pixel-resolution convolution session

The optional ndx_update shares the existing convolution-session state
layout. It scans the current input against the prior snapshot and
marks the clipped 3x3 output neighborhood of every changed pixel,
rather than expanding whole dirty tiles. This conservative support is
exact for a stride-one 3x3 convolution with unchanged weights, although
some outputs can remain numerically equal because of zero weights or
cancellation. It calls tensor_csel once for the selected positions,
in ascending spatial order. Only affected output tiles are copied;
individual selected pixels overwrite the copies, preserving unrelated
values and prior versions. Dense fallback reports actual full spatial
work. Numeric no-ops return the original state without convolution.
The input scan, full snapshot copy, pixel mask, position array and
tile copy costs remain explicit. All existing shape and work bounds
are preserved. This is not a full neural graph optimization or an
automatic policy switch.

The independent rational oracle checks 1,218 values/metadata over six
transitions (corner, no-op, overlapping interior edits, opposite
corner, full density, no-op). The first fixture selects four spatial
positions rather than 36 tile-expanded positions and copies one tile.
It compares full outputs across pixel, tile, dense fallback and the
existing scalar reference inside every runtime, checks old state
preservation and rejects three invalid inputs. No timing claim until
real-weight measurement. State remains immutable by caller contract.

## Original-weight density and temporal control

The same five-frame sequence as cifar_conv_session is retained, with
an additional three-policy experiment. Dense, tile and pixel sessions
produce the same complete HWC result every frame. All six permutations
are executed after warm-up, weights loaded once. The independent FP64
oracle from the earlier sequence is unchanged and checks 163,840
values. Initial cache construction and final dense materialisation are
counted. Expected convolution positions: dense 5,120; tile 2,880;
pixel 1,186 (1024,9,0,9,144). This is 76.84% fewer positions than dense
and 58.82% fewer than tile, not measured latency or RSS. For pixel mode
the harness requires the gather primitive and confirms actual position
count, not merely a mask size. Timings include snapshot scans, copies,
allocation, arithmetic and materialisation. Aggregate RSS is not a
per-policy memory measurement. No change to existing model or golden.
