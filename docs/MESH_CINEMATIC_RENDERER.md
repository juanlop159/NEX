# Mesh cinematic renderer — experimental

The opt-in renderer extends the semantic scene contract with indexed
triangles, direct microfacet lighting, bounded secondary rays and rigid
surface correspondence. It runs as NEX code with no pretrained weights
or proprietary generation API. This is a small reference renderer, not
a production renderer or learned generator.

## Input

In a fresh directory copy examples/creator/mesh-studio.json to mesh.json.
The tool creator_mesh.nex accepts -1 preflight, 0 all frames, or positive
N to render frame N-1. Width/height are 8..512, frames 1..120, fps divides
48000. The existing ten-field camera row is retained.

Each object row has ten fields:
[id, start_x, start_y, start_z, end_x, end_y, end_z, material_index,
 flat_vertices_xyz, flat_triangle_indices].
Coordinates are millimetres. IDs 1..254 are unique; 0 is sky.
An optional two-field suffix [yaw_start_mrad,yaw_end_mrad] animates
rotation about world Y, both in [-6284,6284]. Translation and yaw are
linear across the sequence. Face indices are zero-based. Degenerate
triangles and invalid indices are rejected. Up to 24 objects, 128
vertices per object and 128 triangles total. A zero-yaw suffix
preserves legacy output. This is not skeletal deformation.

Each material [r,g,b,roughness,metalness] uses integer q1000 linear
albedo and material parameters. Roughness >=80 avoids singular
microfacet limits. Direct GGX distribution, Schlick Fresnel and
Schlick-GGX geometry contribute to diffuse/specular response.
Per-face geometric normals face the incident ray; smooth shading,
UV textures, transmission and subsurface scattering are not implemented.

Each light row [x,y,z,r,g,b,power_milli,radius_mm] defines a colored
point or a square horizontal four-sample light. Inverse-square
attenuation is bounded near the emitter. Rays test local-space AABBs
and then analytic triangle intersections. Shadow rays stop at the
light. This is fixed quadrature rather than a physically calibrated
area emitter. ambient_q1000 controls approximate fill; ao_radius_mm
enables four local visibility probes. exposure_q1000 controls a
Reinhard-like mapping with gamma 2 (not calibrated sRGB).
samples is 1 or 4; the latter averages four radiance samples before
display mapping. The semantic passes remain center sampled.

The preflight bound is width*height*frames*(triangles+objects) times
a conservative number of rays per pixel. Budget 30 million logical
units, not an elapsed-time prediction. A preview still admits the
entire job before writing output.

## Secondary light

creator_mesh_bounce.nex uses the same input plus bounce_q1000 0..1000.
Zero selects the exact reference path. Otherwise a bounded mirror ray
and four diffuse secondary directions sample the scene's primary
lighting. The resulting approximate color transfer is added to the
primary radiance. The work bound is increased conservatively. This
is deliberately not an unbiased Monte Carlo estimator, a calibrated
global illumination solution, or a claim of energy conservation.

## Motion and temporal transport

The five base PNG passes follow SEMANTIC_SCENE.md. Prior visible
points are computed by taking the current point to object-local
space, applying the previous pose and checking previous ray
visibility. creator_mesh_history.nex adds history_NNN.png: RGB24
expected previous camera depth in mm, zero for invalid motion.
The first frame has no history. The extra pass does not modify the
base five pass encoding.

In a separate trusted directory supply previous.png, previous-id.png,
current-id.png, motion.png, previous-depth.png and history.png.
Use creator_mesh_transport.nex -1 T for a no-write report or
creator_mesh_transport.nex 0 T to generate transported.png and
repair.png. T is an integer depth tolerance in mm, 0..1000. A
nearest-neighbor sample must satisfy visibility, identity, and a
nonzero previous depth matching the expected depth within T. The
report separates depth-rejected samples from already uncovered
pixels. A smaller tolerance may reject legitimate sloped-surface
samples after quantization; this is a conservative heuristic, not
a guarantee of perceptual temporal correctness. No image pixels are
hallucinated; a downstream stage must fill uncovered content.

## Verification and limits

The independent geometry oracle transforms triangles into world
space and uses plane intersections plus a Gram-matrix barycentric
solve, rather than the renderer's Moller-Trumbore and AABB path.
The hosted tests cover geometry, temporal motion, supersampling,
bounce fallback, depth guarding and refusal before output. See
MESH_CINEMATIC_EVIDENCE.md for isolated results and pending checks.
The renderer is opt-in and does not modify neural model dispatch
or prior scene behavior. A learned refinement pipeline and visual
quality comparisons remain future work.
