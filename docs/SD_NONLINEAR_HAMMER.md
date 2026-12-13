# Nonlinear hammer contact — research

A free hammer mass interacts with one coordinate of a bounded passive
modal network. The four integer hammer fields are
[node,mass_mg,stiffness_N_m2,gap_nm]; hammer_initial is [position_nm,
velocity_um_s]. Node indices are zero based. Mass is 100..100000 mg,
stiffness 1e6..1e10 N/m², gap 0..1000000 nm. Initial mechanical energy
must not exceed 0.05 J. These are admission bounds, not calibrated
instrument material values.

Let d = x_hammer - q_node - gap. The unilateral potential is

    V(d) = k max(d,0)^3 / 3.

The force is the discrete gradient (V(d1)-V(d0))/(d1-d0), evaluated
without cancellation using the piecewise cubic expression and its
continuous limit. The passive network midpoint matrix is preplanned.
Its unit response and the free hammer mass give a positive compliance
a. The endpoint penetration is d1 = d_free - a F. A bounded 52-iteration
bisection solves F = discrete_gradient(d0,d1). The force acts with
equal and opposite signs on the two subsystems.

The elastic method has exact-arithmetic energy balance
E1-E0 = -network_damping_loss. Energy includes hammer kinetic energy
and the stored unilateral potential. The model is a lumped interaction,
not a measured felt constitutive law or distributed string simulation.

## Dissipative contact

Set contact_damping_micro_Ns_m (0..100000000). With c in N s/m,

    F = max(0, G + c (max(d1,0)-max(d0,0))/h)
    contact_loss = (F-G)(d1-d0)

where G is the elastic discrete gradient and h=1/48000 s. This force
law is nondecreasing in d1. Its clipping prevents tension; the loss
is nonnegative for both compression and release. Zero damping uses
the exact elastic code path. The ledger reports network and contact
losses separately. Contact loss is dissipated mechanical energy,
not a calibrated temperature or heat-transfer simulation.

## Authoring

Use fresh working directories and a verified compatible hosted runtime.
Copy the corresponding examples/creator JSON file into the working
directory, then:

    nex run /absolute/path/to/NEX/tools/creator_hammer_audio.nex -1
    nex run /absolute/path/to/NEX/tools/creator_hammer_audio.nex 0

    nex run /absolute/path/to/NEX/tools/creator_hammer_visco.nex -1
    nex run /absolute/path/to/NEX/tools/creator_hammer_visco.nex 0

Preflight does not write a WAV. The render writes hammer.wav or
hammer-visco.wav (48 kHz stereo PCM), an energy ledger and the same
manifest. Observation weights mix modal velocities, not acoustic
pressure. Fades and peak limiting affect PCM only, not mechanical
energy. Count <=96000 and count*(n*n+52)<=8000000, in addition to the
network budget; these are bounded work estimates, not latency claims.

To soundtrack independently rendered video, copy hammer-sequence.json
and use creator_hammer_sequence.nex -1 or 0. Its sample count is exactly
frames*48000/fps; fps must divide 48000. Render writes resonance.wav.
After success, with frame_000.png through frame_NNN.png in the job
directory, use the existing movie command. For the three-frame fixture:

    nex movie . 60 3 sequence.avi

This is a separate soundtrack workflow, not automatic learned-video
generation or integration into the SD15 default sequence job.
No changes to historical dispatch, numerical tolerances or goldens.

## Validation

    python3 tests/audio_hammer_check.py
    python3 tests/audio_hammer_visco_check.py
    python3 tests/audio_hammer_check.py /absolute/path/to/nex
    python3 tests/audio_hammer_visco_check.py /absolute/path/to/nex
    python3 tests/audio_hammer_sequence_check.py /absolute/path/to/nex

Independent oracles use full-state pivoted elimination and Simpson
quadrature over the positive penetration segment. Checks include
contact onset/rebound, non-contact, lossless network, zero damping,
energy balance, refusals, PCM and AVI packets. A frozen runtime can
exercise isolated sources; it is not a clean build of the branch.
See the local evidence record for exact limits. No acoustic fidelity,
real-time performance or production instrument claim.
