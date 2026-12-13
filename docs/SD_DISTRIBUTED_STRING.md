# Distributed string mechanics — research

This opt-in stack models a transverse string on a uniform spatial grid
with fixed ends and a fixed 48 kHz time step. It is a numerical
physical model, not a calibrated instrument or acoustic radiation model.

## Grid and sources

String input is the integer row
[length_um, linear_density_mg_per_m, tension_mN, segments, damping_milli_per_s].
Length, linear density, tension and damping are converted to SI.
There are N+1 samples including two fixed zero-displacement boundaries,
4 <= N <= 128, subject to Courant admission.

Let h=1/48000, dx=L/N, m=mu*dx, c=sqrt(T/mu), lambda=c*h/dx,
and d=h*gamma/2. The centered recurrence at interior nodes is

    q_next = (2*q - (1-d)*q_prev + lambda^2*D*q + h^2*f/m)/(1+d)

where D is the dimensionless second difference. Require lambda^2<=0.81.
The state is two consecutive displacement arrays. A source row
[kind,index,height_nm] selects a triangular pluck (0), a sine mode (1)
or rest (2, with both remaining fields zero). Initial plucks have zero
centered velocity. The physical energy is discrete half-step kinetic
energy plus the cross product of adjacent spatial differences:
E=(m/(2*h^2))*||q-q_prev||^2 + T/(2*dx)*(D1*q).(D1*q_prev).
The identity E_next-E = h*f.u - h*m*gamma*||u||^2 uses the centered
velocity u=(q_next-q_prev)/(2*h). It is not the instantaneous continuum
energy, and the scheme exhibits lattice dispersion.

The dispersion inspector reports c, lambda, and continuum versus
undamped lattice frequencies. A simply supported stiff-string variant
adds EI bending via the squared Dirichlet Laplacian. Its
rigidity_nano_Nm2 is EI in 1e-9 N m^2; beta=EI*h^2/(mu*dx^4).
Admission requires 4*lambda^2+16*beta<=3.24. Bending cross-energy is
EI/(2*dx^3) times the dot product of the two discrete Laplacians.
Continuum inharmonicity and numerical dispersion are reported separately.

## Force and observations

A pickup [position_q1000000,gain_q15] interpolates adjacent nodes
and observes backward-difference velocity. Two such rows define the
stereo mix. A point force uses the transpose interpolation (reciprocity)
and must be strictly interior with both adjacent nodes interior.
A pulse [start_sample,duration_samples,position_q1000000,
signed_impulse_micro_Ns] has a normalized half-sine shape; overlapping
pulses add. Their sampled integral equals the specified signed impulse.
These are prescribed external forces, not measured hammer contacts.

## Coupled body

One centered resonator has [mass_mg,frequency_mhz,damping_milli_per_s].
A bridge [position_q1000000,stiffness_N_m] applies reciprocal elastic
forces between the string interpolation and body displacement. Both
systems use the same centered recurrence. A conservative combined
mass-normalized stiffness row bound limits the Courant number.
The cross term k*(q_pick-y)_prev*(q_pick-y)_current/2 is part of the
total energy. A bridge pickup adds a third signed Q15 body gain;
the sum of absolute gains cannot exceed 32767. This is an interior
elastic link, not a calibrated moving endpoint or soundboard FEM.

## Spatial contact

A hammer [position_q1000000,mass_mg,stiffness_N_m2,gap_nm,
damping_micro_Ns_m] starts with hammer_initial=[position_nm,velocity_um_s]
and must be initially separated at both time levels. The contact
potential is V=k*max(d,0)^3/3, with relative penetration d.
Fractional compliance is precomputed. A 52-iteration monotone
discrete-gradient root solves force across the two-step penetration
interval; force acts in opposite directions on hammer and string.
The averaged endpoint potential is included in half-step energy.
Contact dissipation is separate from string damping. The ideal
elastic limit has zero contact dissipation.

The spatial bow uses a fixed interior position and piecewise constant
controls [duration_samples,velocity_um_s,normal_force_mN,friction_q10000].
The force cap is load times coefficient. Implicit centered velocity
projection solves ideal stick/slip. A positive bristle_N_m adds a
tangential elastoplastic state; zero selects ideal Coulomb friction.
Its stored energy, plastic dissipation and algorithmic endpoint loss
are separate. Neither variant models velocity weakening, moving bow
position, or establishes realistic Helmholtz motion.

## Authoring

In a fresh working directory copy the corresponding JSON file from
examples/creator. With a compatible verified hosted NEX runtime:

    nex run /absolute/path/to/NEX/tools/creator_string_audio.nex -1
    nex run /absolute/path/to/NEX/tools/creator_string_audio.nex 0

Other standalone tools use the matching names creator_string_bridge,
creator_string_hammer, creator_string_bow and creator_string_stiff,
each with -1 preflight and 0 render. They emit a manifest and write
their respective string*.wav. Rendering also reports energy ledgers.
PCM is a velocity observation, not sound pressure. Edge fades and
common limiting apply only to the PCM. Input/sample/work bounds are
logical admission budgets, not real-time performance guarantees.

creator_string_modes.nex reads string-modes.json and prints diagnostics.
For independently rendered video, creator_string_sequence.nex reads
string-sequence.json, preflights (-1) or writes resonance.wav (0).
It requires fps dividing 48000 and exact frames*48000/fps samples.
With matching frame_000.png through frame_NNN.png, the existing
movie command produces AVI, e.g. nex movie . 60 3 sequence.avi.

The modules are opt-in. Default learned-image/video dispatch, native
backend coverage and historical tolerances/goldens are unchanged.
No measured acoustic fidelity, calibrated material model, runtime
speed or full instrument claim. See SD_DISTRIBUTED_STRING_EVIDENCE.md
for isolated evidence and pending conformance.
