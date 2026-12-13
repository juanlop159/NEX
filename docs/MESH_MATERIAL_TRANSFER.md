# Mesh material transfer — experimental

This opt-in bridge connects the existing rigid triangle-mesh renderer to
causal surface memory. It uses the existing GGX shader, colored direct
lights, geometric visibility, approximate ambient fill and HDR display
mapping. It is not a new neural model or inverse rendering of arbitrary
photographs. Geometry, roughness, metalness, lighting and exposure must
be supplied by the scene author. No pretrained weights or remote
generation service are required.

At a fixed visible material point, the current direct/ambient shader
is separable by color channel and quadratic in the base color: Schlick
Fresnel is affine in base color, diffuse includes its product with base
color, and the specular and ambient terms are affine. Three shader probes
at 0, 0.5 and 1 therefore determine each channel's HDR polynomial.
The material probe replaces its texture with constant neutral colors
but retains roughness and metalness. Reference beauty is evaluated
separately. A relative residual check guards this specific shader model.
This does not apply to arbitrary multibounce lighting, cross-channel
materials, changes to geometry or roughness, or a different renderer.

The descriptor stores stable object identity, one-based face index,
object-local XYZ normalized by the maximum absolute object extent,
nine response coefficients per sample, dimensions and exposure.
Sky is ID/face 0 and is not reconstructed. Descriptor arrays do not
contain the actual sampled albedo or target RGB. A validation fixture
changes texture/base colors without changing the descriptor bytes.
Face-local history is intentionally conservative: adjacent triangle
seams may reject otherwise useful observations.

Historical RGB8 is decoded through the renderer's gamma-2 Reinhard
display map. Inversion uses a bounded monotone quadratic bisection.
Reject saturated byte 255, weak/nonmonotone responses (minimum
derivative below .02), negative response offset beyond tolerance,
and bytes outside the representable endpoint range. Quantization
remains lossy; a recovered albedo is an estimate, not exact material
identification. All three channels must be admitted. A prior observation
must have the same object and face, be strictly earlier, and lie inside
the local coordinate radius. Weighted albedo is averaged with
distance and age weights. The estimate is relit through the current
curve; blend is in linear HDR. A partial blend refuses saturated
candidate channels, since their original HDR value is unknown.
Unsupported, protected and zero-blend pixels remain exact bytes.
No reconstructed result feeds back into the observation bank.
Spatial averaging can blur textures or cross material color boundaries
within a face; use the sensitivity test rather than assuming restoration
is beneficial.

## Workflow

Copy examples/creator/mesh-transfer.json to mesh.json in a fresh
directory. The bridge accepts the existing explicit mesh schema only;
8..16 width/height, 1..8 frames, at most 1024 samples, one beauty
sample per pixel, and a conservative fourfold parent work budget.
Procedural/rigged scene adapters and antialiased transfer are future
work. No default renderer modifications.

    nex run /path/to/NEX/tools/creator_mesh_transfer.nex -1
    nex run /path/to/NEX/tools/creator_mesh_transfer.nex 0

Mode -1 admits the scene without writing. Mode 0 writes
mesh-transfer.json plus separate mesh_NNN.png reference beauty,
mesh-id_NNN.png and mesh-face_NNN.png RGB24 maps. Reference
beauty is not automatically used as an observation.

Supply trusted aligned candidate_NNN.png, observed_NNN.png and
eligible_NNN.png (replicated binary RGB masks, disjoint), and copy
examples/creator/transfer-policy.json. Set radius_q1000 10..2000,
horizon 1..7, blend_q1000 0..1000. The example full blend is a
reproducible comparison case, not a recommended default.

    nex run /path/to/NEX/tools/creator_mesh_transfer_restore.nex -1
    nex run /path/to/NEX/tools/creator_mesh_transfer_restore.nex 0

The restorer reads only the descriptor, candidate and masks.
Mode -1 evaluates without writing, 0 writes the sequence, positive
N writes frame N-1. frame_NNN.png contains restored bytes;
source_NNN.png RGB24 identifies the nearest historical anchor
(one-based linear index), support_NNN.png RGB24 counts admissible
observations. The source is not the complete weighted sample list.
Only trusted local job data should be used; writes are not atomic.
See MESH_MATERIAL_TRANSFER_EVIDENCE.md for the measured limitations.
