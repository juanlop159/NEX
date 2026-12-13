# Bowed modal networks — research

Two bounded contact models drive the existing passive mechanical network
at 48 kHz. Both use the same Cholesky factor and unit-force response.
They model a prescribed moving contact at one lumped coordinate, not a
distributed bowed string, rosin temperature, hair geometry or a measured
instrument. Neither establishes realistic Helmholtz motion.

## Common input

The zero-based node selects the driven coordinate. A bow row is
[duration_samples, velocity_um_s, normal_force_mN, friction_q10000].
One to 32 rows must cover exactly the requested sample count. Velocity
is signed, at most 5 m/s in magnitude. Normal force is 0..50 N and
the coefficient is 0..2. The force cap is their product. Controls are
piecewise constant and may reverse or release the contact.

## Ideal Coulomb model

Let u_free be the unloaded network midpoint velocity at the selected
coordinate and alpha = h*(A^-1)[node,node]/2, where h=1/48000 and A is
the existing positive definite midpoint matrix.

    F = clamp((v_bow-u_free)/alpha, -cap, cap)
    u = u_free + alpha*F

Within the cap, the midpoint relative velocity is zero (stick).
Outside it, the force saturates (slip). Zero cap applies no force.
The static and kinetic coefficients are equal. This is a monotone
contact law, not a velocity-weakening friction model.

External work is h*F*v_bow. Friction dissipation is h*F*(v_bow-u)
and the network loss is nonnegative damping work. The exact arithmetic
balance is E_next-E = external_work - friction_loss - network_loss.

## Compliant elastoplastic model

The optional model adds a tangential elastic displacement z and
stiffness k=bristle_N_m in N/m (100..10000000). The endpoint spring
force is solved with the same midpoint mechanics:

    F_trial = k*(z+h*(v_bow-u_free))/(1+k*h*alpha)
    F = clamp(F_trial,-cap,cap)
    z_next = F/k

The signed plastic increment is h*(v_bow-u)-(z_next-z). Multiplying
it by F gives nonnegative plastic dissipation. Endpoint spring
integration also dissipates k*(z_next-z)^2/2, reported separately as
algorithmic loss. Total energy includes k*z^2/2. The energy balance
includes both losses and network damping. On sudden load release
the endpoint method resets z; its released storage is counted as
algorithmic loss, not measured physical heat. This is a first-order
contact-state update, not a claim of high-order accuracy.

## Standalone rendering

Use a verified compatible NEX runtime and a fresh directory. Copy the
corresponding examples/creator JSON file into that directory:

    nex run /absolute/path/to/NEX/tools/creator_bow_audio.nex -1
    nex run /absolute/path/to/NEX/tools/creator_bow_audio.nex 0

    nex run /absolute/path/to/NEX/tools/creator_bow_bristle.nex -1
    nex run /absolute/path/to/NEX/tools/creator_bow_bristle.nex 0

Preflight emits a manifest without writing WAV. Rendering writes
bow.wav or bow-bristle.wav, followed by energy ledger and manifest.
The observation rows mix modal velocities, not pressure; the PCM
fade and limiter are separate from physical energy. The sample limit
is 96000 plus the inherited network work budget. Initial mechanical
energy is bounded at 0.05 J. No real-time performance claim.

## Validation

    python3 tests/audio_bow_check.py /absolute/path/to/nex
    python3 tests/audio_bow_bristle_check.py /absolute/path/to/nex
    python3 tests/audio_bow_render_check.py /absolute/path/to/nex
    python3 tests/audio_bow_bristle_render_check.py /absolute/path/to/nex

Full-state independent solves check both contact regimes, reversals,
unloaded contact, energy and invalid inputs. PCM and ledger checks
compare both hosted routes and an independent quantization oracle.
The new authoring tools are opt-in; no default Creator dispatch or
historical goldens changed. See the evidence record for test limits.
