# VECTOR

Paths, exact-coverage rasterisation, strokes, dashes, gradients, boolean operations and SVG, in the host and in `lib/vector.nex`. It is made so a program (or an AI that writes one) can draw fine, complex pieces and then **measure** what it drew: a path is an array of numbers, every kernel is a pure function, the same program gives the same bytes, and every claim below has a test that can fail.

![PLATE 011](../assets/plate-011.png)

*PLATE 011 is drawn by [`art/sketch/plate11.nex`](../art/sketch/plate11.nex) with this kit. The sheet is a scene; it is written as `plate11.svg` too, and `tests/plate11_art.py` draws that SVG with resvg and compares. 37 of its 44 readings are as written; the 7 crosses are shown (the round caps and round joins of Fig. 3 and the four circle areas of Fig. 6: polygons inscribed in a circle read a few parts in ten thousand short).*

Nothing here claims to beat Illustrator, Inkscape, Cairo or Skia. It says what exists, how it was checked, and where it stops. The only timing reported is one measurement on one machine (see *Measured, once*).

## Layers

| Layer | Where | What |
|---|---|---|
| Kernels | `cmd/nex/studio_vector*.go` | `vec_*`: path text, transforms, flattening, bounds, area, exact-coverage fill and mask, stroker, dasher, boolean operations, SVG reader and writer. Host primitives: they exist on the Go host, **not** in `nexvm`. |
| Library | `lib/vector.nex` | `vx_*`, written in NEX: matrices, paints, shape builders, drawing, scenes, clipping, offsets. |
| Tests | `tests/vector.nex`, `tests/vector_check.py`, `tests/vector_mutate.py`, `tests/plate11_art.py` | References written in NEX, independent oracles in Python, hand-written mutants, the plate. |

Images are the packed RGB arrays of STUDIO (`w*h*3` numbers, 0 to 255, up to 4000 per side). A *scene* is a NEX list; see below.

## Paths and matrices

A path is a flat array of numbers, one command after another:

| Opcode | Command | Numbers that follow |
|---|---|---|
| 0 | `M` move | `x y` |
| 1 | `L` line | `x y` |
| 2 | `Q` quadratic Bezier | `cx cy x y` |
| 3 | `C` cubic Bezier | `c1x c1y c2x c2y x y` |
| 4 | `A` SVG elliptical arc | `rx ry rotation_degrees large sweep x y` (flags 0 or 1) |
| 5 | `Z` close | |

An empty array is the empty path. A path must start with a move; a drawing command after `Z` starts a new subpath at the previous start. Every number must be finite and at most 1e9 in magnitude, a path has at most 1 000 000 commands, and anything else stops the program with a message. `vec_path_parse(text)` reads SVG path data (all of `MmLlHhVvCcSsQqTtAaZz`, implicit repetition, scientific notation, arc flags glued to the next number) and `vec_path_format(path)` writes it back (six decimals).

A matrix is six numbers `[a b c d e f]` with `x' = a x + c y + e` and `y' = b x + d y + f`, the SVG convention. `vec_transform(path, m)` keeps arcs as arcs: the image of an ellipse under an affine map is an ellipse, and its new radii and rotation come from the singular value decomposition of the map, so a rotated, sheared or mirrored arc stays exact.

| Call | Meaning |
|---|---|
| `vec_path_parse(text)` / `vec_path_format(path)` | SVG path data to a path and back. |
| `vec_transform(path, m)` | A new path, arcs included. |
| `vec_bounds(path, m)` | `[x0 y0 x1 y1]`, exact: curve extrema, not control points. |
| `vec_flatten(path, m, tol)` | Polylines `[n closed x0 y0 ...]` one after another; every point of the curve is within `tol` of them (see below). `tol` is in the destination space, 1e-6 to 1000. |
| `vec_length(path, tol)` | Length of the flattened path. |
| `vec_area(path, m)` | Exact signed area (Green's theorem: Gauss-Legendre of sufficient degree for Beziers, 16-point rules for arcs). Each subpath is closed implicitly. |

**Flattening is a guarantee, not a hope.** A piece of a cubic is emitted as its chord when both inner control points are within `tol` of the chord *segment*. The curve is inside the convex hull of its control points and the distance to a segment is a convex function, so the whole piece is then within `tol`. Otherwise the piece is split in two (de Casteljau). Arcs are cut by the exact angle step `2 acos(1 - tol / r)`. A curve that would need more than 2^24 pieces, or a call that would produce more than 4 000 000 points, stops with a message.

## Exact coverage

`vec_fill(img, w, h, path, rule, paint, opacity, mode)` and `vec_mask(w, h, path, rule)`.

The coverage of a pixel is the area of the pixel that the region occupies, computed exactly (to floating point), not sampled. For one row, edges are clipped to the row and cut at pixel boundaries; each pixel then holds a few straight pieces in its unit box, and whatever lies left of the box is a vertical piece on its left side (the winding number is the signed number of edges a ray to the left crosses). Inside the box the pieces are cut at every height where two of them cross; between two consecutive heights their order from left to right is fixed, the filled length at each height is a straight line, and the trapezoid rule integrates it exactly. The fill rule (`0` non-zero, `1` even-odd) is applied to the running winding number, so overlapping, self-intersecting and opposite-wound contours are handled by the rule itself and not by a clamp on a signed area. Rows are computed in parallel; the result does not depend on the scheduling (checked with `GOMAXPROCS=1`).

Curves are flattened to 0.0002 pixel (device space) before filling, so what is exact is the coverage of **the polygon the curve is cut into**; the sum of the coverage falls short of the true area of a circle by at most `tol x perimeter`.

`mode` is the blend of `img_blend` (0 normal, 1 add, 2 multiply, 3 screen, 4 overlay, 5 soft light, 6 difference) and gives the same bytes as `img_blend` where the coverage is 1. A fully covered pixel becomes the paint bit for bit in mode 0. `vec_mask` returns a 3-channel image of the coverage (0 to 255) that `img_mix` takes as a mask, which is how clipping is done (`vx_clip`).

**Paints** are arrays: `[0 r g b a]` solid (rgb 0 to 255, alpha 0 to 1); `[1 m0..m5 spread x1 y1 x2 y2 n (off r g b a)*n]` linear; `[2 m0..m5 spread cx cy r fx fy n (off r g b a)*n]` radial with a focal point inside the circle. The matrix maps gradient space to the destination; spread is 0 pad, 1 reflect, 2 repeat; at most 256 stops, offsets non-decreasing in 0..1, a hard stop shows the later colour, a gradient with no extent paints its last stop. Colours are interpolated unpremultiplied in sRGB. `vx_rgb`, `vx_rgba`, `vx_hex`, `vx_linear`, `vx_radial`, `vx_paint_xf` build them.

**Compositing is by coverage, not by area.** Two shapes whose edges cross inside the same pixel are composed as independent coverages (as Skia, Cairo and every scanline renderer do); the pixel can then differ from the true area composite. Measured against resvg at 16x on two overlapping shapes: at most 26 levels in the few pixels where the edges meet.

## Strokes and dashes

`vec_stroke(path, m, width, join, cap, miter_limit, dashes, dash_offset, tol)` returns the outline of the stroke as a path in device space, to be filled with the **non-zero** rule (`vec_fill(..., 0, ...)`). The stroke is made in user space (so a non-uniform matrix gives an elliptical pen, as in SVG) and then mapped by `m`.

The outline is the union of simple positively-oriented convex polygons: a rectangle per segment, a wedge per join and a cap per end. Filled with non-zero the union is exact whatever the path does to itself. Joins: 0 miter (falls back to bevel when `1 / sin(theta / 2)` exceeds the limit, the SVG rule; the limit is 1 to 1e6), 1 round, 2 bevel. Caps: 0 butt, 1 round, 2 square. Inside a curve the joins are round, so a curve is offset smoothly; at the vertices of the original path the requested join is used. Round pieces are polygons inscribed in the circle with sagitta at most `tol`.

Dashes: an array of lengths (at most 1024, none negative, not all zero; an odd count is repeated, as in SVG). A zero-length dash is a dot with round caps, a square with square caps, nothing with butt caps. On a closed subpath the last dash is joined to the first when both touch the start. A dash that would start exactly at the end of the path is not drawn. More than 2 000 000 dashes stops with a message. Width zero, an empty path or a lone move draw nothing; a negative width is refused.

## Boolean operations and offsets

`vec_bool(a, rule_a, b, rule_b, op, tol)`: `op` 0 union, 1 intersection, 2 difference (a minus b), 3 exclusive or. Both operands are flattened and snapped to an integer grid of `2^-27` of the largest coordinate, so every test is exact integer arithmetic. All crossings and touchings are found and the edges cut there (repeated, because a cut point is rounded to the grid), the plane is split into horizontal slabs between vertex heights, a winding number per operand is walked left to right in each slab, and an edge is on the boundary of the result when the result is inside on one side and not on the other (horizontal boundary pieces come from comparing neighbouring slabs). The boundary pieces are chained into closed loops and stripped of collinear vertices. The result has line segments only (curves were flattened) and the orientation of an SVG circle (outer boundaries positive, holes negative), so it fills correctly with either rule.

`vx_offset(path, d)` grows (`d > 0`) or shrinks (`d < 0`) a closed region by round-joined stroke: union with, or difference from, the stroke of width `2|d|`. Limits: at most 60 000 edges, coordinates within 1e7. Offsets with miter or bevel corners, and offsets that keep curves as curves, are **not** implemented.

## SVG

`vec_svg_read(text)` returns a scene `[width, height, items]`; `vec_svg_write(scene)` returns SVG text; `vx_scene_render(scene, w, h, background)` draws it. Items are lists: `[0 opacity]` begins a group (composited as a unit, then blended with that opacity: a copy of the backdrop is drawn on and mixed back, which is exactly group opacity), `[1]` ends it, and `[2 path ctm fill_rule fill fill_opacity stroke stroke_opacity width join cap miter dashes dash_offset]` is a shape (an empty paint array means none; gradient matrices map to the element's user space).

**Read: `svg`, `g`, `path`, `rect` (with `rx`, `ry`), `circle`, `ellipse`, `line`, `polyline`, `polygon`, `defs`, `linearGradient`, `radialGradient`, `stop`;** attributes and `style` declarations `transform` (all six functions), `fill`, `stroke`, `fill-opacity`, `stroke-opacity`, `opacity`, `fill-rule`, `stroke-width`, `stroke-linejoin`, `stroke-linecap`, `stroke-miterlimit`, `stroke-dasharray`, `stroke-dashoffset`, `color`, `visibility`, `display`; `viewBox` and `preserveAspectRatio`; gradient `gradientUnits`, `gradientTransform`, `spreadMethod`, `xlink:href`/`href` inheritance, focal point; colours `#rgb`, `#rgba`, `#rrggbb`, `#rrggbbaa`, `rgb()`, `rgba()`, `currentColor`, `transparent` and the 148 CSS names; lengths in px, pt, pc, mm, cm, in.

**Refused with a message that names the cause, never skipped:** any other element (`style`, `use`, `text`, `image`, `clipPath`, `mask`, `filter`, `pattern`, `marker`, `symbol`, `switch`, `a`, `foreignObject`, a nested `svg`), `clip-path`, `mask`, `filter`, `marker*`, `mix-blend-mode`, `paint-order`, `vector-effect`, `shape-rendering: crispEdges`, `fill-rule: inherit`, `hsl()` and other colour functions, external or missing paint servers, negative sizes, bad transforms, bad path data, entity declarations, more than one root, nesting deeper than 64, more than 200 000 elements, files over 16 MB. Metadata elements and elements of other XML namespaces (editor data) are ignored, because they never render. Unknown attributes that cannot change the picture are ignored.

The writer emits one `path` per shape with its `transform`, `defs` for gradients (user-space units), and groups for opacity; colours are written as 8-bit hex and numbers to six decimals. `write(read(write(x)))` equals `write(x)`.

## Library `lib/vector.nex`

| Group | Calls |
|---|---|
| Matrices | `vx_m`, `vx_identity`, `vx_translate`, `vx_scale`, `vx_rotate`, `vx_rotate_about`, `vx_skew_x`, `vx_mul(a, b)` (b first), `vx_inv`, `vx_det` |
| Paint | `vx_rgb`, `vx_rgba`, `vx_hex`, `vx_hexa`, `vx_stop_list`, `vx_stop_put`, `vx_stops2`, `vx_stops3`, `vx_linear`, `vx_radial`, `vx_paint_xf` |
| Paths | `vx_pm`, `vx_pl`, `vx_pq`, `vx_pc`, `vx_pa`, `vx_pz`, `vx_cat`, `vx_line`, `vx_rect`, `vx_rrect`, `vx_circle`, `vx_ellipse`, `vx_poly`, `vx_ngon`, `vx_star`, `vx_xf` |
| Drawing | `vx_canvas`, `vx_fill`, `vx_fill_ex`, `vx_stroke`, `vx_stroke_ex`, `vx_mask`, `vx_clip` |
| Scenes | `vx_svg_scene`, `vx_scene_render`, `vx_svg_render`, `vx_scene_svg` |
| Regions | `vx_union`, `vx_intersect`, `vx_subtract`, `vx_xor`, `vx_bool`, `vx_outline`, `vx_offset` |

```
use "lib/vector.nex";
fn main() {
  let w = 200; let h = 120;
  let img = vx_canvas(w, h, 16380898);
  let gs = vx_stops2(1778224, 13145646);
  img = vx_fill(img, w, h, vx_rrect(20, 20, 160, 80, 14, 14), vx_identity(), vx_linear(20, 20, 180, 100, gs, 0));
  img = vx_stroke_ex(img, w, h, vx_circle(100, 60, 28), vx_identity(), vx_hex(1778224), 1, 0, 5, 1, 1, 4, array(0), 0);
  png("out.png", w, h, img);
  write_text("out.svg", vec_svg_write(vec_svg_read("<svg xmlns='http://www.w3.org/2000/svg' width='40' height='40'><circle cx='20' cy='20' r='15' fill='#c63'/></svg>")));
  return 0;
}
```

## How it is checked

`tests/vector.nex` (220 checks, run by `test.sh`) uses references written in NEX from the definitions: a Sutherland-Hodgman clip of the polygon to every pixel box (exact for simple polygons) and a 32 x 32 sample winding reference for self-intersecting ones; exact rectangle overlaps for both rules; the flatness guarantee measured on dense samples; closed-form areas for strokes, caps, joins, rings, dashes and miter tips; the gradient formulas written again per pixel; exact convex clipping and Steiner's formula for the boolean operations and offsets.

`tests/vector_check.py` (numpy, Pillow, matplotlib, resvg) compares with independent programs: exact polygon clipping in numpy; matplotlib's Agg (an exact-area scanline coverage); resvg for whole documents. resvg anti-aliases with a few sub-scanlines, so at 1x it is itself approximate; each scene is therefore rendered by resvg at 16x and averaged down, and that is what the kernels are compared with. The same file asserts every refusal, every bad call, the adversarial inputs, and that the output does not depend on the number of threads.

**Measured on the runs recorded here** (levels are of 255; the thresholds asserted are set from these runs with a margin and are written next to each check in `tests/vector_check.py`):

| What | Against | Worst | Mean |
|---|---|---|---|
| Coverage of 60 random simple polygons, 18 x 18 | exact polygon clipping in numpy | 0.0000 levels (below 1e-9 of coverage) | 0.0000 |
| Coverage of 80 polygons crossing every canvas edge, both windings | the same | 0.0000 | 0.0000 |
| Sum of coverage of 20000-vertex and random polygons | shoelace area | below 1e-9 relative | |
| Coverage of 30 polygons, 40 x 32 | matplotlib Agg | 2.7 (Agg keeps 8 bit coverage) | 0.032 |
| Pentagram, bow tie, spiral under both rules | 24 x 24 winding grid (sampled, so itself good to about 1/24) | 5.3 | 0.02 to 0.11 |
| Flattening, 40 cubics (a quarter with overshooting control points) at three tolerances; 25 arcs | 4001 points of the curve; arcs from the SVG definition recomputed in numpy | 0.75 of the tolerance (cubics), 0.996 (arcs); never above 1 | 0.47 to 0.67 |
| Butt-cap dashes, 40 random patterns and offsets | width times on-length by an independent walker | 0.0000 area units | |
| Miter tip at 1, 5, 20, 45, 90, 140 degrees | closed form `h^2 (cot(theta/2) - sin(theta)/2)` | below 1e-6 | |
| Circle ring area at tolerance 0.05, 0.005, 0.0005 | 2 pi R w | 0.72, 0.075, 0.0076 area units | |
| Round stroke of a cubic | distance to the curve, 8 x 8 samples | 13.1 (sampling) | 0.08 |
| Booleans of 30 convex pairs, four operations | exact convex clipping | below 1e-5 relative | |
| Booleans of 24 random concave or holed pairs, four operations, 250 000 points each | the predicate on the winding numbers | 0 mismatching points | |
| Two circles, four operations | the lens by its closed form | 0.005 to 0.026 area units of 970 to 6300 | |
| 147 colour names | resvg | 0 | 0 |
| A document with every supported element | resvg at 16x | 7.0 | 0.058 |
| 16 random scenes in each of 26 categories (fills, strokes, dashes, gradients, opacity, viewBox) | resvg at 16x | fills 1.6 to 2.8; strokes 4 to 28 (one near-cusp scene: 194); gradients at 1x 1.6 | 0.001 to 0.10 |
| The oracle itself | resvg 16x against 32x | 2.6 | 0.025 |
| The oracle at 1x | resvg 1x against resvg 16x on one scene | 46.8 | 0.88 |
| This kernel on that same scene | resvg 16x | 2.9 | 0.041 |
| Two shapes whose edges cross inside pixels | resvg at 16x | 25.6 (the coverage-compositing limit) | 0.04 |

The refusals are checked too: 55 unsupported SVG documents each stopped with a message that names the cause, and 41 bad calls (non-finite, huge, malformed, degenerate parameters) each stopped with a message. 1 200 random calls of the kernels (random paths, matrices, widths, dashes, tolerances) produced no crash; the first 500 found one call that did not finish (a tolerance of 1e-6 on a 12 pixel canvas piled tens of thousands of edge pieces into a few pixels), which is now refused with a message in 0.2 s and is a test. Dashes along curves differ from resvg's by a fraction of a pixel of phase (its worst scene: 236 levels at 0.1 percent of the pixels), for the reason under *Limits*.

`tests/vector_mutate.py` applies 68 hand-written mutants (a flipped sign, a swapped comparison, a dropped term, an off-by-one, a wrong constant, a missing case) to copies of the kernels and the library, builds each and runs both suites. On the run recorded here 67 are caught (the first run caught 55 of 71: its survivors showed a missing test for a curve whose control points overshoot the chord, for a pixel centre exactly on a hard stop, for a viewBox with an origin, for a scene scaled differently in x and y, and for matrix products with every entry non-zero, and four mutants that built nothing or changed nothing were rewritten or dropped as equivalent). One mutant survives and is argued to be equivalent: dropping the cancellation of opposite coincident edges in the boolean boundary changes nothing observable, because such a pair closes a loop of two vertices that the loop assembly drops, or an out-and-back spike that the simplification removes; it is listed in `tests/vector_mutate.py` as such and run with `--equivalent`.

## Limits, stated

- Host only: `nexvm` has none of the `vec_*` kernels, so programs that use them are outside the dual-VM differential corpus (`tests/nexvm_native.py` excludes `vec_`).
- Exact coverage is exact for polygons; a curve is the polygon it is cut into (0.0002 pixel for fills). Round joins, round caps and circles in strokes and booleans are polygons inscribed with sagitta at most 0.01 (`vx_tol`), which is why their areas read a few parts in ten thousand short; PLATE 011 shows those readings as crosses.
- Coverage compositing differs from area compositing where two shapes' edges meet inside one pixel.
- resvg, Skia and Chrome bevel any join within about one degree of a full reversal whatever the miter limit; this kit follows the SVG rule (miter while `1 / sin(theta / 2)` is within the limit), so it differs from them there. Their dash phase along a curve is measured on an approximate curve length; this kit measures the flattened path (within `tol`), so dashes along curves can differ from theirs by a fraction of a pixel in phase.
- Near-cusp joins inside a stroked curve are round (the union of discs), which can differ from renderers that offset the curve by quadratics.
- Linear and radial gradients only (no conic, mesh or pattern fills); colours are RGB in sRGB with no colour management, no CMYK.
- No text shaping and no font files: lettering is the stroke font of the plates (`art/sketch/font.nex`) drawn as paths; no text on a path, no clip paths or masks as scene items (use `vx_clip`), no markers, no filters.
- Booleans flatten curves and do not keep them; offsets are round-joined only.
- Hard bounds, all refused with a message: 4 000 000 flattened points per call; 3 000 edge pieces inside one pixel (a tolerance far finer than the shape; found by fuzzing); 60 000 edges and coordinates within 1e7 for booleans; 2 000 000 dashes; 256 gradient stops; images up to 4000 per side.
- No benchmark against other renderers has been made.

## Measured, once

One run on one Apple M4 Mac (16 GB), nothing else running: 40 curvy filled and stroked paths on a 1000 x 1000 canvas took 0.41 s with `nex run` of a scene-from-SVG program (this includes starting the interpreter, parsing the SVG, rendering and writing the PNG), and 0.08 s for the same SVG through `resvg_py` in a Python process (a Rust renderer; it includes its PNG encoding). resvg is faster on this scene; this is a single measurement, not a benchmark, and says nothing about other scenes or machines.
