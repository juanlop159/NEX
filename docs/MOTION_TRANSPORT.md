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

## Depth projection and sparse repair contract

ndp_project maps pinhole source coordinates through yaw and translation
into target coordinates, with target-camera Z for visibility and near
plane clipping. ndp_warp uses the existing two-pass forward splat.
ndp_certify compares known target Z and coverage; unknown target depth
is never treated as a match. This is a depth compatibility test, not
a mathematical guarantee of appearance or identity. The coverage-only
mask ndp_candidates is explicitly weaker.

ndp_tiles schedules disjoint core rectangles only where the binary
retain mask rejects at least one pixel. Read halos are clipped to the
image, may overlap, and their work counts include overlap. ndp_repair
accepts exact halo-shaped arrays and copies only rejected core pixels;
all retained features are unchanged. Its mathematical invariants can
be tested without a neural model. No assertion that actual model
evaluation can be restricted to these rectangles is made: global
attention and normalization may require a larger dependency region.
See the [Creator depth workflow](CREATOR.md#depth-guided-camera-and-repair-maps-experimental).

## Bounded harmonic completion and learned anchor projection

nhf_fill is a non-neural discrete harmonic baseline. The unknown-only
Dirichlet graph has a unique solution when at least one pixel is fixed
on the connected rectangular lattice. Multi-source BFS initializes
the unknowns; sparse CG solves per channel and the returned residual
is recomputed directly. Residual convergence is distinct from visual
correctness. The original mask is not erased after a fill.

nmi_anchor independently projects known normalized colors onto the
requested forward-noise marginal. nmi_sample uses the existing
unconditional CIFAR10 denoiser and fixed anchor noise across steps,
then reimposes the exact reference at alpha=1. A fully known mask
bypasses model I/O and inference. Mixed masks are full-frame model
calls, not a demonstrated sparse model or conditional posterior.
The first gate is unchanged known pixels and independent numerical
parity; the second is held-out visual quality against harmonic and
unconditional baselines. No image-to-video neural model is established.
