# Visibility-aware motion transport

This experimental video primitive separates spatial correspondence from
new feature synthesis. It does not estimate depth, optical flow, object
identity or camera pose. A model or deterministic scene can supply those
quantities. With HWC features, source-to-target (dy,dx) motion, positive
depth and confidence, nmt_splat performs two deterministic passes:
first find the nearest contributing depth at every target, then scatter
bilinear weights only from surfaces within a caller-defined absolute
depth band. Normalize by accumulated weight. Empty target pixels have
zero mass and zero depth; they are not inferred to be black surfaces.
Offscreen contributions are discarded; no wrap or invented pixels.

nmt_resolve blends explicitly retained transported features with newly
generated features using min(1,mass)*retain. A missing source or zero
retention gives the new features exactly; full coverage and retention
gives the transported features exactly. The retention mask is a caller
decision, not an automatically calibrated confidence. Transparent or
nonrigid objects, inaccurate flow, moving lighting and multiple surfaces
within a pixel may require a different model or lower retention.

The implementation uses bounded per-frame arrays, no pairwise pixel
matrix, and two passes with at most four destinations per source. This
is standard geometric transport/visibility mathematics, not a claim of
a novel graphics theorem. It is an explicit composable alternative to
requiring an image generator to reconstruct all temporal relationships
implicitly. It can be tested independently of neural weights. The
rational target-gather oracle verifies identity, integer translation,
subpixel motion, collisions/depth exclusion, holes and residual blending
(288 values, six refusals) on the three runtime paths. No trained video
model, perceptual-quality improvement or production acceleration is
claimed. Future experiments must measure motion/occlusion accuracy and
compare generation with and without transport on held-out sequences.

## Procedural rain scene

A deterministic 64x48 eight-frame fixture contains a translated opaque
human silhouette, stationary urban background and translating rain.
The source flow and both depth maps are analytic. At each transition the
target depth explicitly guards retained features, and known procedural
RGB supplies the new regions. The independent Python gather oracle
verifies each retained pixel, holes, fresh regions, and all eight PNGs.
The scene intentionally simplifies transparency, lighting, anatomy and
weather. It validates geometric transport, not neural scene generation.
The dedicated workflow archives actual NEX-emitted PNGs with a numerical
report. Native execution is also included in normal IMAGE conformance.
