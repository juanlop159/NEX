# Persistent material fields — experimental

A coordinate-based, fitted RGB material representation on top of the
existing causal HDR texture memory. This is a regularized linear model
over fixed nonlinear features, not a deep neural generator. It learns
coefficients from explicitly admitted material observations, without
external pretrained weights or an external numerical package.

Three bases:
- 0: affine, four features, twelve RGB coefficients.
- 1: quadratic, ten features, thirty coefficients.
- 2: quadratic plus two separable Fourier bands (angular frequencies
  four and eight in each local coordinate), twenty-two features,
  sixty-six coefficients.

The fit minimizes weighted squared albedo residuals plus ridge times
total observation weight times the squared non-intercept coefficients.
The intercept is not penalized. One positive-definite normal matrix
serves the three channel right-hand sides. Cholesky factorization
and triangular solves are implemented in NEX; nonpositive or
numerically insufficient pivots refuse. This bounded reference is
not a general-purpose high-condition-number least-squares library.

## Causal restoration

Use #98 mesh-transfer descriptors and separate candidate, observed
and eligible PNGs. Invert admissible historical RGB8 to albedo;
respect identical object and face identities and strictly earlier
observation times. Weight the observations by reciprocal frame age.
Fit at most once per face per output frame, within the history horizon.
Require at least max(6, feature count) observations and a historical
anchor strictly within the supplied spatial radius. The radius gate
is not a proof of interpolation coverage; the fit itself uses all
admitted observations of that face in the horizon. Clip predicted
albedo to [0,1], relight with the current transfer response, and
blend in HDR before encoding. Protect unsupported/noneligible pixels
and never admit reconstructed pixels as observations.

Optional basis 3 chooses a model on the latest historical observation
frame, fitting only older observations. It requires six earlier and
four held observations; compare to the earlier mean material and
accept only an error below both .01 and .85 times that baseline.
Among admitted candidates choose the lowest error; then refit the
selected basis on the whole earlier history with age weights.
If none qualifies, preserve the candidate. These are conservative
fixed heuristic thresholds, not calibrated confidence. No current or
future target pixels enter selection.

Copy examples/creator/field-policy.json to field-policy.json.
Fields: radius_q1000 10..2000, horizon 1..7, blend_q1000 0..1000,
basis 0..3, ridge_q1000000 1..1000000. The inherited small temporal
job limits remain (2..16 width/height, 1..8 frames, 1024 samples).

    nex run /path/to/NEX/tools/creator_texture_field.nex -1
    nex run /path/to/NEX/tools/creator_texture_field.nex 0

Mode -1 evaluates without writing, 0 exports all frames, positive
N exports frame N-1. Outputs: frame_NNN.png, source_NNN.png RGB24
(one-based nearest historical anchor), support_NNN.png RGB24
(number of samples contributing to the fitted field, not local
neighbors). Report includes the count of successful face/frame fits.

## Independent persistent atlas

material-samples.json contains basis 0..2, ridge_q1000000,
chart_q1000 (three coordinates per sample, [-1000,1000]),
albedo_q1000 (three linear values per sample, [0,1000]),
weight_q1000 (one in [1,1000] per sample). Sample count from
max(6, feature count) through 1024.

    nex run /path/to/NEX/tools/creator_material_field_fixture.nex 12
    nex run /path/to/NEX/tools/creator_material_field_train.nex -1
    nex run /path/to/NEX/tools/creator_material_field_train.nex 0
    nex run /path/to/NEX/tools/creator_material_field_render.nex 0 128 128 0

The fixture uses an analytic material deliberately within the feature
family; it is not arbitrary image super-resolution. Training writes
material-field.json with schema, basis, ridge, sample count and
coefficients. Rendering uses only the checkpoint, width/height
2..128 and z_q1000 in [-1000,1000]. The output material.png is
quantized linear albedo RGB8, not a color-managed display image.
Only trusted local checkpoints should be admitted. Unseen coordinates
are extrapolations; the standalone atlas has no uncertainty map.

## Existing mesh renderer integration

Copy mesh-transfer.json from examples/creator to mesh.json in a
fresh directory with material-field.json, and material-tile.json
from examples/creator. The tile configuration chooses a zero-based
material index, dimensions 2..64, period_mm 1..20000, axis 0/1/2
(XY/XZ/YZ), nearest or bilinear filter 0/1, and z_q1000.
The field is baked once into the existing periodic material tile
kind 7. The first five material values (base RGB, roughness,
metalness) are preserved. The selected material texture is replaced
in the in-memory job only. The existing renderer retains geometry,
visibility, lighting, motion and other materials.

    nex run /path/to/NEX/tools/creator_material_field_mesh.nex -1
    nex run /path/to/NEX/tools/creator_material_field_mesh.nex 0

Outputs the standard five mesh passes. This is periodic atlas mapping,
not seam-free UV unwrapping, arbitrary neural texture inference, or
direct continuous evaluation in the shader. Tile seams can be visible.
Use a fresh trusted output directory; writes are not atomic.
See PERSISTENT_MATERIAL_FIELDS_EVIDENCE.md for actual tests and limits.
