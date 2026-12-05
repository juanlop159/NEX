# NEX homeostatic execution research — policy contract R01

Status: pure policy prototype on the hosted runtime; no real scheduler
integration or measured hardware performance. The compiler remains the
critical native bootstrap path.

## Biological abstraction

Physiological regulation combines fast reflexes, slower regulation,
local autonomy, anticipatory signals and competing demands. Rather than
simulate organs literally, NEX investigates a multi-rate supervisor.
The immutable semantic core is separate from the adaptive policy.
Only the latter may adjust permitted execution decisions.

Proposed architecture:
- Sensor plane: timestamped, bounded observations, with missing/stale
  measurements explicit.
- Fast protection: hysteresis and sustained recovery, hard quotas and
  typed resource ownership. Never relax correctness or isolation.
- Slow allocator: redistribute a conserved resource budget across
  workloads, with floors and rate limits.
- Predictive plane (future): estimate demand with an explicit model,
  uncertainty and validation against a non-predictive baseline.
- Effector plane (future): apply choices at safe points only; choose
  among independently validated semantically equivalent implementations.
- Evidence plane (future): record observations, model version, allowed
  actions, decisions and failures for deterministic policy replay.

The scheduler must have a fixed-policy fallback when observations are
invalid, the model fails or a controller oscillates. The policy cannot
rewrite source, grant privileges, free live references, change exact
arithmetic, silently reduce precision, or replay external side effects.
A software crash is not in general recoverable by retrying.

## Executable policy kernels

`lib/homeostasis.nex` adds two pure, deterministic i64 functions.

For quota allocation, qA+qB is fixed. Define
g=(dA-qA)-(dB-qB). Outside a deadband choose a signed transfer q
toward the larger margin, limited by floor(|g|/2), step and donor
quota above its minimum. A'=A+q, B'=B-q. For fixed demand, g'=g-2q,
so its magnitude cannot increase or cross zero under this rule.
Quotas cannot go below their floors. The bound of 10^12 permits
checked intermediate arithmetic. Quantization and capacity floors
can prevent convergence; this is not an optimal allocation theorem.

Fast protection enters at pressure >= high, releases only at
pressure <= low and sufficient consecutive quiet samples. It returns
a mode request; the caller must maintain sample counts and enforce
safe actions. No hardware clock or actual memory manipulation.

## Evidence

Tests enumerate 1,331 small quota states, check conservation, rate
limits, antisymmetry, no overshoot, numeric bounds and hysteresis.
A deterministic artificial 40-tick scenario alternates demands 90/10
to 10/90, with total quota 100 and at most 10 units transferred per
tick. The fixed 50/50 policy predicts 1600 unserved units; the adaptive
policy predicts 460. Service is measured before reallocating.
These are model-derived expected results, not real throughput, CPU
energy savings or benchmark claims. Both VM paths must match.

Before connecting to a runtime, compare against static allocation,
fair queueing and established controllers across adversarial traces,
measure overhead, oscillation, settling time, starvation, latency,
memory and energy on matched real workloads, and reject adaptations
that break the semantic contract. Independent human review remains
required for production resource and safety changes.

## Prior art

Physiology: https://pubmed.ncbi.nlm.nih.gov/3277888/
and https://pubmed.ncbi.nlm.nih.gov/21684297/
Autonomic computing / MAPE-K: https://technav.ieee.org/topic/autonomic-systems/
Feedback-based resource management: https://pdxscholar.library.pdx.edu/compsci_fac/20/

The research hypothesis is that language-level contracts combined with
multi-rate adaptive policies can yield measurable advantages on
selected workloads. These fields already exist; no novelty or global
superiority claim follows from this prototype.

## R03 — first runtime integration: heap pacing (December 2026)

`bootstrap/heap.nex` applies the three kernels to a real decision of the
native runtime: when a copying collector should run and how it should fail.
The regulated variable is the soft limit of the active semispace; the signal
is post-collection occupancy (live bytes per mille of the limit). The rules
are transcriptions, with one documented inversion: in `bio_budget_step` a
larger budget raises pressure, while a larger heap limit lowers occupancy,
so the limit grows above the band and shrinks below it. Protection and
recovery are `bio_protect_mode` and `bio_recovery_mode` with essential =
live + request, capacity = space size and reserve = 1/16 of the space.

Constraints kept from R01/R02: decisions are taken only at a safe point (the
collection), use no clock, never change program semantics, never free a live
object, and fall back to a fixed limit when adaptation is off. Exhaustion is
reported as a null allocation the program can handle; nothing is retried
silently.

Measured on one deterministic workload (see `bootstrap/README.md`): the
adaptive limit used 4× less peak headroom than the fixed full-space policy
at the cost of 29 collections instead of 1. That is a trade-off, not an
improvement claim; a cost model (copy volume versus resident memory) and
workloads beyond synthetic ones are needed before choosing defaults.
