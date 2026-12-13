# Orthotropic plate mode planning — experimental

A thin, homogeneous, simply supported rectangular plate with material axes
parallel to its edges. Unlike the isotropic plate, it has distinct Young
moduli along x and y and independent in-plane shear modulus. This is not a
calibrated wooden soundboard, a coupled string-bridge simulation, or a FEM.

The input is a JSON array:
`[a_um,b_um,h_um,rho,Ex_MPa,Ey_MPa,Gxy_MPa,nu_xy_q10000,m,n,decay_milli,gain_q15,exchange]`.
The stiffer material axis is x (Ex >= Ey). The reciprocal Poisson ratio is
nu_yx = nu_xy Ey/Ex. The denominator 1 - nu_xy nu_yx must be positive.
Lengths, density, modal indices and the long-wavelength approximation are
bounded; final acoustic mode admission is shared with the body renderer.

For bending stiffness D11, D22, D12, D66, the angular frequency squared is

`(D11 kx^4 + 2(D12 + 2D66) kx^2 ky^2 + D22 ky^4)/(rho h)`.

All stiffnesses use h^3/12, with reciprocal elastic compliance. The mode
frequency is quantized to millihertz. Gains and decay are explicit inputs,
not material properties inferred by this model.

In a fresh directory, copy examples/creator/orthotropic-plan.json to
orthotropic-plan.json and run a verified compatible hosted runtime:

    nex run /absolute/path/to/NEX/tools/creator_orthotropic_plan.nex

Copy the resulting audio_body_modes array into a compatible acoustic-body
job (not the entire planner output). The example uses illustrative
parameters, not a measured spruce specimen. No new job fields, native
dispatch, default rendering changes, or production fidelity claims.

Validation:

    python3 tests/audio_orthotropic_check.py
    python3 tests/audio_orthotropic_check.py /absolute/path/to/nex

The first command checks the independent Python model and invariants.
The second additionally checks exact quantized parity on run and interpret,
and rejects invalid inputs. Full clean-build Linux and Apple Silicon
conformance remains a separate requirement.

## Direct sequence job input

The experimental Creator integration accepts `audio_orthotropic_modes`
as a list of one to eight material rows, mutually exclusive with
`audio_body_modes` and `audio_plate_modes`. It requires a valid soundtrack
source and audio_fps; still-image jobs refuse this field. The manifest
retains `audio_body_source: "ideal-orthotropic-plate/1"` and the exact
resolved modes. The existing body gain and work limits still apply.
The transition harness accepts --audio-orthotropic-modes FILE containing
the same list. Direct modal and material-derived jobs with identical
resolved modes must produce identical PCM, including through recovery.
No changes to default silence, numerical tolerances or historical goldens.
