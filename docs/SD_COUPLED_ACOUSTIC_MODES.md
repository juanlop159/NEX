# Passive coupled acoustic modes — research

This module replaces independent decay with a bidirectional mechanical
connection for two generalized coordinates. It is not a full string,
bridge geometry, soundboard FEM, or calibrated radiation model.

The eight integer inputs are:
`[mass1_mg,mass2_mg,f1_mhz,f2_mhz,bridge_N_m,damping1_micro_Ns_m,damping2_micro_Ns_m,bridge_damping_micro_Ns_m]`.
Initial state is `[x1_nm,x2_nm,v1_um_s,v2_um_s]`. The rest frequencies
are those of the isolated coordinates. The bridge adds spring and
viscous forces with equal and opposite signs. Positive masses and
restoring stiffness, nonnegative damping, and bounded frequencies
are required before rendering.

For M diagonal, K symmetric positive definite, C symmetric positive
semidefinite, solve M q'' + C q' + K q = 0. The midpoint velocity u is

`(M + h C/2 + h^2 K/4) u = M v - h K q/2`,

then q_next = q + h u, v_next = 2u - v. The 2x2 solve is preplanned;
h = 1/48000 seconds. With quadratic mechanical energy E, the exact
arithmetic identity is E_next - E = -h u^T C u. Roundoff is evaluated
by independent full-state midpoint tests. The spectral bound is a
conservative admission check, not a claim of phase accuracy or
continuous-time equivalence. Implicit midpoint introduces dispersion.

In a new directory copy examples/creator/coupled-audio.json as
coupled-audio.json. Using a compatible verified hosted NEX runtime:

    nex run /absolute/path/to/NEX/tools/creator_coupled_audio.nex -1
    nex run /absolute/path/to/NEX/tools/creator_coupled_audio.nex 0

The first command is preflight, the second writes coupled.wav,
48 kHz stereo 16-bit PCM. The channels observe the two velocities,
with a fixed gain, short edge fades and shared peak limiting.
They are not acoustic pressure and do not imply physical stereo
placement. The default Creator sequence renderer remains unchanged.

Validation:

    python3 tests/audio_coupled_check.py
    python3 tests/audio_coupled_check.py /absolute/path/to/nex

The independent four-state Gaussian elimination oracle checks passive
energy, decoupling, randomized state trajectories and invalid inputs.
The hosted checks additionally compare run/interpret state and WAV
outputs. Full clean Linux/macOS CI is required; isolated mathematical
comparison is not a NEX execution. No measured instrument fidelity,
performance improvement, or frontier audio quality claim.
