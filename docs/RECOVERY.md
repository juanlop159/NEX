# NEX homeostatic execution research — compensation and recovery R02

Status: pure deterministic policy candidate; not a clinical model or
runtime integration. Stacked on R01. Native bootstrap remains the critical path.

## Model

The useful physiological abstraction is that compensation has a finite
operating envelope. Feedback cannot replace a lost essential resource.
The supervisor separates observable pressure from resource feasibility.
The following modes are execution policy requests, not medical diagnoses:

- 0 normal: ordinary admission.
- 1 compensation: resource pressure or insufficient reserve; bounded response.
- 2 critical: essential demand exceeds capacity, or post-critical recovery
  is interrupted. Withhold optional work; signal the resource deficit.
- 3 recovering: essential demand and reserve fit, pressure is low, but
  the consecutive quiet-sample requirement has not yet been met.

Critical and recovery modes withhold optional admission. No promised
progress is possible when essential demand itself exceeds capacity.
A quiet counter saturates at the required hold and resets on failure.
Only valid consecutive observations count; the adapter must reset on
missing or stale samples. No physical time is inferred from a sample count.
Resource quantities must use consistent units; pressure has its own units.

The decision and counter are pure functions. Callers must apply them once
per accepted observation and pass the newly computed quiet count to the
mode function. Observations must represent one consistent snapshot.
Actions need independent validation at safe points; no revocation of live
references, privilege changes, altered numeric semantics or replay of
side effects is authorized by these functions.

## Acceptance

The dual-VM suite checks 1,296 bounded combinations, a sustained recovery
trace, interrupted recovery and saturation. A positive optional budget
never consumes essential demand or the reserved capacity. If essential
demand exceeds capacity, the decision is critical irrespective of pressure.
This is finite-domain checking, not a universal proof or performance result.
Future work: compare against admission control baselines, test noisy/stale
telemetry and reserve estimation, connect only to a validated scheduler
with fixed-policy fallback, and measure actual overhead and recovery.
