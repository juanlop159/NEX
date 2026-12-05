# NEX systems research — biological control and cross-domain computation

This is a research direction, not a claim of biological fidelity, clinical
validity, novelty, or superior performance. NEX remains a general-purpose
language. There are two distinct tracks:

1. Use biological organization as inspiration for runtime policies, while
   keeping language semantics deterministic, memory-safe and independently
   verifiable.
2. Express mathematical models of physical, biological and musical systems
   using common state, units, time, events and conservation contracts.

## Initial executable primitives

`lib/systems.nex` provides two deliberately small, pure functions.

- `bio_budget_step`: negative feedback with an inclusive deadband,
  rate-limited actuation and saturation. Assumes more budget increases the
  observed pressure. A controller is not a stability guarantee for an
  arbitrary plant. The caller supplies all state and measurements.
- `bio_exchange`: signed discrete exchange between equal-sized abstract
  reservoirs. q=trunc((a-b)*rate/1000), with rate in [0,500]. Apply both
  updates simultaneously. Conservation follows algebraically:
  (a-q)+(b+q)=a+b. The cap prevents crossing equilibrium in one step.
  Quantization may stall near equilibrium. This is not a pharmacokinetic,
  renal, cardiovascular or patient model.

Both use checked i64 with a 10^12 bound to make intermediate products
safe. The controller does not modify the runtime, scheduler or compiler.
The example and tests execute on the current hosted VM paths; a native
standalone port is future work.

`tests/systems.nex` checks 2,205 finite small states against conservation,
positivity, antisymmetry and monotone imbalance, plus analytic fixtures,
controller saturation and a synthetic closed-loop plant. This is bounded
evidence, not exhaustive proof for arbitrary inputs or systems.

## Proposed architecture (not implemented)

| Mechanism | Transferable abstraction | Acceptance gate |
|---|---|---|
| Homeostasis and anticipatory regulation | explicit sensors, bounded controller, actuators | trace and stability analysis; never change observable program semantics |
| Nervous system | sparse event graph, time-ordered messages | deterministic delivery, latency and throughput against dense baseline |
| Metabolic budgets | resource quotas and measured cost model | energy, latency and memory benchmarks on identical workloads |
| Immune response | fault containment, typed isolation, verified recovery | fault injection, no silent corruption or unsafe self-modification |
| Circulation and exchange | capacity-limited graph flows | mass/resource balance and bounded queues |
| Biological models | dimensional types, hybrid continuous/discrete states | analytic solutions, convergence and documented provenance |
| Music and media | common rational timeline, multirate sampling | reproducible timing, pitch, phase and synchronization |

The shared intermediate representation should explicitly distinguish pure
calculations from state transitions, resource effects and external I/O.
An adaptive execution policy may choose only equivalent implementations
within declared precision and resource bounds. It must not rewrite the
meaning of a program, bypass safety checks, or silently degrade accuracy.
Deterministic replay must record policy inputs and decisions.

The model layer should eventually support typed units, rates, conserved
quantities, events, ODE solvers with error estimates and reproducible
initial conditions. Interoperability with SBML and CellML is a future
gate, not an implemented import/export capability. Scientific models
require provenance, calibration, sensitivity analysis, and validation
appropriate to their intended use. No clinical deployment is implied.

## References and prior art

- Physiological feedback, feedforward and adaptation: https://pubmed.ncbi.nlm.nih.gov/3277888/
- Integrative homeostasis: https://pubmed.ncbi.nlm.nih.gov/32210840/
- Neuromorphic computing at scale: https://doi.org/10.1038/s41586-024-08253-8
- Systems biology model representation: https://sbml.org/documents/specifications/
- Model credibility and intended use: https://doi.org/10.1186/s12967-023-04290-5

These established fields are foundations and comparators, not evidence
that NEX is first or that biologically inspired mechanisms are always
better. Native self-hosting remains the critical compiler path.

## Homeostatic execution policy

See [HOMEOSTASIS.md](HOMEOSTASIS.md) for the candidate multi-rate supervisor contract and executable pure allocation/protection rules. Runtime integration remains pending.
