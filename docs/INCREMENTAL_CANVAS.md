# Incremental sparse canvas

The existing immutable sparse coefficient payload can now be compared
against its previous version. ni_dirty merges sorted sparse values
(omitted detail = zero) and maps each changed Haar basis coefficient to
its exact square spatial support. A 2D difference grid records affected
tile rectangles in constant work per changed support, followed by one
prefix-sum pass. The dirty tile mask is conservative: overlapping
coefficient changes can cancel in pixel space, but no pixel outside
the marked union can change under this transform. Explicit zero and
absent detail are semantically equal. Rectangular edge tiles are clipped.

ni_refresh reconstructs only marked tiles from the new validated sparse
payload and returns their sorted IDs, HWC arrays and dirty metadata.
The caller owns previous-version tiles and may reuse clean ones. No
dense canvas or inverse is allocated; the result does retain all dirty
tile outputs, so an all-dirty update can occupy a full image payload.
The difference grid and mask use tile-grid storage rather than pixel
storage, with the existing 1M scalar cap. Sparse lookup and validation
costs remain explicit. No neural inference or cross-tile attention is
skipped by this reference function, and it is not an automatic cache
coherence mechanism for arbitrary neural graphs.

The independent oracle expands each signed basis support and gathers
tiles directly, covering insertion, identical rewrite, deletion, coarse
and detail changes on a non-square canvas with non-divisible tile size.
All clean values must equal the previous dense reconstruction, and
every returned tile must equal the new dense reconstruction. Four
invalid requests are refused across the existing execution routes.
