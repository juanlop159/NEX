# Visual frontier execution track

Owner direction: advance image and video together with the general-purpose
language and physical/audio subsystems. This track implements the
long-term contract in DIRECTION.md; quality targets are not measured
superiority claims. Do not abandon visual development while audio work
continues. Coordinate with independent Vision host research (#66).

The target is an editable, reproducible, local NEX program that a coding
agent can construct from a creative brief, without a mandatory proprietary
generation API. The program describes a persistent world and timeline,
and can invoke licensed learned components for details it cannot
procedurally synthesize. The engine must eventually support both authored
and learned content; neither is a substitute for the other.

## Parallel work

1. Language: stable scene/timeline and tensor semantics, self-hosted
   compiler/runtime progression, bounded memory, error reports and
   deterministic asset provenance. Native backend parity is a gate.
2. Vision: preserve exact original-weight reference, validate longer
   trajectories and visible quality; optimize measured bottlenecks and
   add newer licensed open model architectures after reference parity.
3. Scene and editing: move from analytic geometry to mesh/material/
   lighting/animation representation, explicit visibility, semantic
   IDs, masked preservation and compositing; add independent tests.
4. Video: persistent scene state, camera motion, occlusion and repair,
   temporal feature conditioning, then trained video operators. Integrate
   the independent audio physics lane with an exact frame/sample clock.
5. Learning: differentiable operators, gradient checks, small reproducible
   training, licensed datasets and checkpoints. A language alone does
   not create frontier-quality weights; hardware and training are real
   constraints.

## Quality gates

Keep numerical parity separate from visual quality. Build held-out
tasks covering text and composition, identity/pose across frames,
camera control, temporal stability, material/lighting realism, localized
edits, native resolution and duration. Freeze prompts, seeds, checkpoints,
settings and output hashes. Measure execution time, peak RSS and compute
cost. Use independent metrics and blinded side-by-side evaluation when
comparing against accessible creative systems (including Seedance,
GPT Image, Nano Banana and Higgsfield workflows). Do not extrapolate
from a synthetic scene or a low-resolution short trajectory; report
failures and access limitations.

Initial scene implementation: research/semantic-scene-renderer, see
SEMANTIC_SCENE.md. Current geometric reference is deliberately simple
and establishes exact pass/visibility/edit contracts, not visual
quality equivalence. Existing SD1.5 and the independent Accelerate
host remain separate; a learned refinement stage must be validated
before any integration or performance claim.

## Handoff

At each continuation inspect main, active PR heads and exact CI gates.
Keep visual and acoustic development moving in parallel; prioritize
validation and integration rather than accumulating unchecked commits.
Avoid conflicts with Codex's active host/model work. Preserve previous
goldens and reference behavior. Record exact measured results, blockers
and the next falsifiable experiment.
