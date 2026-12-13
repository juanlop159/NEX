# Driven modal networks — research

A finite prescribed force excites one generalized coordinate of the passive
network. A pulse is [start_sample,duration_samples,node,signed_impulse_micro_Ns].
Sample intervals are half open and zero based. For duration N and impulse J,
the midpoint sample is F_j = (J/h) sin(pi/(2N)) sin(pi(j+1/2)/N).
The discrete sine sum makes h sum(F_j) = J in exact arithmetic. Concurrent
pulses add; admission bounds duration, count, absolute peak and total work.

The fixed midpoint integrator solves

    (M + h C/2 + h^2 K/4) u = M v + h (F - K q)/2
    q_next = q + h u
    v_next = 2u - v

The energy identity is E_next - E = F dot (q_next - q) - h u^T C u.
The renderer reports signed external work and nonnegative damping loss
separately from the postprocessed PCM output. This prescribed pulse is a
hammer-like excitation, not nonlinear hammer/string contact, friction,
bow stick-slip, measured pressure or instrument calibration.

## Standalone authoring

Copy examples/creator/forced-network.json to forced-network.json in a
fresh working directory with a verified hosted NEX runtime:

    nex run /absolute/path/to/NEX/tools/creator_forced_network.nex -1
    nex run /absolute/path/to/NEX/tools/creator_forced_network.nex 0

Preflight emits a manifest without writing audio. Render writes
forced-network.wav at 48 kHz stereo and prints a physical energy ledger
followed by the same manifest. Stereo observations mix mechanical
velocities, not acoustic pressure. The work budget includes sample
count times number of pulses and the existing network observation budget.
No default sequence dispatch, calibration or real-time performance claim.

## Evidence

    python3 tests/audio_forced_network_check.py
    python3 tests/audio_forced_network_check.py /absolute/path/to/nex

Independent host tests normalize pulses by explicit summation rather than
the sine identity, solve full first-order midpoint equations, and check
signed impulse, state, energy, refusals, WAV metadata and hosted route
equality. Exact clean-build CI remains required.
