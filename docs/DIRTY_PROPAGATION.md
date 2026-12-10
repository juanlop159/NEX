# Spatial neural dependency propagation

A sparse edit is not automatically a sparse neural evaluation. A
same-shape local operator's dirty output is the set of tiles whose
receptive rectangles intersect a dirty input tile. ndp_expand uses
an integral image of the tile mask to evaluate rectangular dependency
queries in O(tile count) work. ndp_union handles multiple local
dependencies (e.g. pointwise skip mixtures). ndp_global conservatively
marks all output tiles when any input changes; global attention and
spatial GroupNorm must not be treated as local operators.

ndp_conv3 executes only marked output tiles for a same-shape,
zero-padded, stride-one HWC/OHWI 3x3 convolution. The full input is
still resident. Kernel and bias must be unchanged; the input dirty
mask must cover every changed value. Its accumulation order matches
the existing scalar reference (ky,kx,channel); it returns tile IDs,
tile tensors, propagated mask and evaluated spatial positions. The
caller must preserve clean outputs from a compatible old version.
No dense output is allocated, but all dirty outputs are retained.
The existing 50-million work bound applies to evaluated positions.
Changing weights, padding, shape, conditioning or other dependencies
requires suitable invalidation; arbitrary graph-wide correctness is
not claimed.

The fixture checks each single dirty tile and an empty mask at
three rectangular radii, global invalidation and union, then a
learned-operator-shaped synthetic convolution with two input edits.
An independent per-pixel dependency enumeration and rational
convolution oracle checks 862 outputs. Only 36 of 99 spatial
positions are evaluated in the selected case, with exact dense
parity and unchanged clean values. This is an operation-count
experiment, not a speed or quality benchmark; full model reuse
requires tracking global dependencies, learned conditioning and
precision. No pretrained model path is modified.
