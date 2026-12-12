# Adaptive flow integration

This optional reference sampler uses the existing synthetic
checkpoint-backed flow predictor. It is not an adaptive DDPM scheduler;
the time coordinate is continuous flow matching from 0 noise to 1 data.

Euler and Heun proposals are formed from the same committed latent.
The componentwise infinity-norm estimate is

    max_i |heun_i-euler_i| / (atol + rtol*max(|x_i|,|heun_i|)).

A proposal is committed only if this estimate is <= 1. Rejected steps
halve their dyadic interval and reuse the starting velocity. Aligned
accepted steps with estimate <= 1/4 may double their next interval.
Integer ticks over a power-of-two grid (max level 20) represent time
exactly and land at one without accumulated step-time drift. A minimum
step or evaluation-budget exhaustion raises an error rather than
silently accepting a low-confidence result. The controller counts
guided evaluations; actual neural evaluations equal one per guided call
at CFG endpoints 0/1 and two elsewhere. It preserves the input array.
The returned telemetry contains t, next_t, estimate and decision for
every trial, plus accepted/rejected/evaluation counts.

The estimate controls an embedded local discrepancy, not actual global
ODE error, aesthetic quality or a guaranteed speedup. A stiff or highly
curved model can require more work than a fixed grid. The existing
uniform sampler is unchanged. The independent Python oracle uses
Fraction time intervals and independent checkpoint math, tests the
complete trial trace and 16 final latent activations on all three
execution routes, and verifies six invalid/budget cases. Training and
real pretrained flow-model integration are separate milestones.
