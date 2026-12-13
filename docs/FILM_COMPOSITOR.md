# Film composition and finishing — experimental

The tools operate on caller-supplied aligned RGB8 PNGs with width and
height 1..512. The working transfer function is gamma 2, matching the
reference renderer's display transform, not an sRGB/ACES color-managed
pipeline. Inputs must belong to the same resolution, camera and scene
coordinate contract; the tools cannot infer camera calibration from PNGs.
Use fresh job directories. Mode -1 validates/reports without writing;
mode 0 renders. Existing output files may be overwritten.

## Depth compositing

creator_film_composite.nex reads a-frame.png, a-id.png, a-depth.png,
a-normal.png, a-motion.png and corresponding b- files. IDs are
replicated grayscale; zero means background. Depth is big-endian RGB24
millimetres, zero exactly for background. Nonzero IDs require positive
encoded depth. Nearer valid depth wins; equal depths choose lower ID,
then A. All five outputs use the same binary per-pixel selection.
Files: composite.png, composite-id.png, composite-depth.png,
composite-normal.png, composite-motion.png. This is opaque Z
composition, not alpha blending or inter-layer illumination. The caller
must supply consistent globally meaningful identities and prior camera
motion; neither is independently reconstructed by the compositor.

## Repair and masks

creator_film_mask.nex MODE OP RADIUS DILATE reads mask-a.png/mask-b.png
(binary replicated RGB 0 or 255), combines union (0), intersection
(1), or A minus B (2), then applies square-neighborhood morphology
with radius 0..8. DILATE 1 expands, 0 contracts. Out-of-frame mask
samples are zero. Output mask.png.

creator_film_repair.nex MODE RADIUS RETAIN reads transported.png,
fresh.png, repair.png. Expands white repair regions by RADIUS.
Inside these regions output is exactly fresh; outside, RETAIN 0
selects fresh, 1000 selects transported exactly, intermediate values
blend in gamma-2 linear working color. The tool writes resolved.png
and expanded-repair.png. It does not generate fresh pixels itself.
A procedural renderer or downstream licensed neural model must supply
fresh.png. A larger repair region trades retention for regenerated
coverage; no quality guarantee follows from exact byte preservation.

## Finishing

creator_film_finish.nex reads frame.png, id.png, depth.png and
finish.json. The explicit pipeline order is:
1. Decode display bytes to gamma-2 linear values.
2. Depth-adaptive identity-constrained focus filter.
3. Exposure, contrast, saturation and RGB balance.
4. Highlight threshold and separable triangular bloom.
5. Radial vignette.
6. Encode display bytes and add deterministic monochrome grain.

The focus row [focus_mm,band_mm,max_radius] controls an artistic
blur, not a thin-lens ray model. Max radius 0..4 and the local sample
work budget is 3 million. Samples never cross object identity.
Grade row [exposure,contrast,saturation,red,green,blue] uses q1000;
neutral is six 1000 values. Bloom [threshold_q1000,radius,strength_q1000],
radius 0..8, strength 0..2000. Vignette 0..1000. Grain
[amplitude_display_bytes,seed], amplitude 0..32, seed 0..65520.
Disabled effects preserve the neutral source exactly on tested RGB8
fixtures. Output finished.png only; semantic inputs remain unchanged.
This is a deterministic reference finishing system, not a production
color-management pipeline.

## Validation

The registered independent stdlib Python checks validate CRC/filter
decoding, direct square morphology, exact depth composition, temporal
repair endpoints, two-dimensional reference focus/bloom and all
finishing effects. Run each test with the path to a compatible NEX
executable. See PROCEDURAL_FILM_EVIDENCE.md for measured results.
