# Passive modal networks — experimental

A bounded network of 2–8 generalized mechanical coordinates permits
multiple strings and body resonances to exchange energy bidirectionally.
It is not a spatial string discretization, measured instrument model,
soundboard FEM or acoustic radiation solver.

Nodes are integer rows [mass_mg, frequency_mhz, damping_micro_Ns_m].
Edges are integer rows [i,j,stiffness_N_m,damping_micro_Ns_m], with zero
based i < j, no duplicates and at least one nonzero coefficient. The
initial vector contains n displacements in nanometres followed by n
velocities in micrometres per second. Each node has its own restoring
spring. Each edge contributes a symmetric spring/damper Laplacian.

With diagonal M, positive definite K and semidefinite C, solve

    (M + h C/2 + h^2 K/4) u = M v - h K q/2
    q_next = q + h u
    v_next = 2u - v

at h = 1/48000. A Cholesky factor is precomputed once. The bounded dense
solve is O(n^2) per step, not a sparse or real-time performance claim.
A conservative row-sum spectral bound rejects frequencies above 12 kHz.
Midpoint dispersion remains; the bound is not a phase-accuracy guarantee.
Energy and dissipation are evaluated as nonnegative node and edge sums.
The exact arithmetic balance is E_next - E = -h u^T C u.

## Diagnostic WAV

Copy examples/creator/network-audio.json to network-audio.json in a
fresh working directory and use a verified compatible hosted runtime:

    nex run /absolute/path/to/NEX/tools/creator_network_audio.nex -1
    nex run /absolute/path/to/NEX/tools/creator_network_audio.nex 0

Preflight writes no WAV. Render writes network.wav (stereo 48 kHz PCM).
The two observation_q15 rows each contain n signed weights, with absolute
sum <=32767. They mix velocities, not sound pressure. A common peak
policy and short fades apply. The render limits samples to 480000 and
n*n*samples to 8000000. This is a logical work budget, not elapsed time.
The example illustrates sympathetic excitation of an initially resting
coordinate through a shared body, not a calibrated piano recording.

## Evidence

    python3 tests/audio_network_check.py
    python3 tests/audio_network_check.py /absolute/path/to/nex

The host oracle independently solves the full 2n-state midpoint system
by Gaussian elimination and checks energy, uncoupled and lossless
limits, sympathetic motion, invalid inputs, and hosted WAV route parity.
The NEX source and exact clean-build CI still need execution before
integration. No default Creator dispatch or historical golden changes.
