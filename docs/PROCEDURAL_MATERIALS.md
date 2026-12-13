# Procedural mesh and material authoring — experimental

The existing mesh renderer accepts the same explicit indexed geometry and
five-field material rows. New authoring tools produce indexed triangles
from bounded parameters. They use the existing renderer, not an external
3D engine or a neural model.

## Geometry

Copy examples/creator/procedural-mesh.json to procedural-mesh.json in a
fresh directory. Run creator_procedural_mesh.nex with -1 for no-write
preflight, 0 for all frames, or N>0 for preview frame N-1. The job uses
the existing mesh camera, lights and materials. Replace objects with
primitives, never both. Each row is [id,start_xyz_mm,end_xyz_mm,
material_index,kind,args,yaw_start_mrad,yaw_end_mrad] (12 fields).

| Kind | Arguments |
| --- | --- |
| 0 plane | [width_mm,depth_mm] |
| 1 box | [width_mm,height_mm,depth_mm] |
| 2 prism | [radius_mm,height_mm,sides] |
| 3 cone | [radius_mm,height_mm,sides] |
| 4 lathe | [increasing [radius_mm,height_mm] profile,sides] |
| 5 torus | [major_radius_mm,minor_radius_mm,rings,sides] |
| 6 ellipsoid | [rx_mm,ry_mm,rz_mm,rings,sides] |
| 7 terrain | [width_mm,depth_mm,nx,nz,row_major_height_mm] |
| 8 compound | [[kind,args,scale_xyz_q1000,offset_xyz_mm,yaw_mrad],...] |

Dimensions and coordinates are bounded. The entire mesh job is limited
to 128 triangles, as before. Each primitive validates after quantization
to integer mm, including triangle area. Torus, box, prism, cone and
ellipsoid are closed indexed surfaces; plane, terrain and lathe are open.
Compound parts concatenate and rebase face indices without welding,
boolean union or intersection checks. Scaling is positive nonuniform
100..4000 q1000. No recursive compound nesting. The topology inspector
creator_primitive_inspect.nex reads primitive.json containing kind/args
(0..7), emits counts, boundary/manifold/nonmanifold/winding diagnostics,
then all vertex and triangle coordinates.

## Materials

Five-field rows retain the existing solid material. For procedural
albedo extend with [kind,period_mm,alt_r,alt_g,alt_b] (10 fields total).
All colors are linear q1000. Kinds:
1 checker in XYZ, 2 X bands, 3 XZ radial rings, 4 three-octave lattice
value noise, 5 noise-modulated bands (marble-like), 6 noise-modulated
radial rings (wood-like). Period is 1..20000 mm. These are appearance
patterns, not calibrated material measurements.

For inline tiled albedo use [r,g,b,roughness,metalness,7,period_mm,
axis,width,height,linear_rgb8_array,filter]. Axis 0=XY, 1=XZ, 2=YZ,
dimensions 1..64, filter 0=nearest, 1=periodic bilinear. The tile
replaces base albedo; the original roughness and metalness are retained.
All textures are evaluated in object-local coordinates for both primary
and secondary lighting. There is no UV unwrapping, anisotropic filtering,
texture mipmap, normal mapping or image asset filesystem access.

The material inspector reads material.json with materials and samples.
Each sample [material_index,world_xyz_mm,pose_xyz_mm,yaw_mrad] yields
three sampled albedo channels plus roughness and metalness. See
examples/creator/material-library.json.

## Reproduce the study

Use examples/creator/procedural-film-study.json as procedural-mesh.json.
Render with mode 0. The resulting frame_000.png, id_000.png and
depth_000.png may be copied as frame.png, id.png and depth.png for
creator_film_finish.nex and the film-finish.json example. See
FILM_COMPOSITOR.md for the finishing contract.

The isolated evidence verifies topology, material samples and rendering
equivalence to explicit geometry. Full clean-build conformance remains
required. No native-speed, production fidelity or learned-model claim.
