# NEX — long-term engineering direction

Owner-defined direction, recorded 2026-12-11. This is an enduring design
contract, not a claim of delivered capabilities or a release schedule.

## North star

NEX is a general-purpose open-source language and computational platform.
Develop it so a user can ask an assistant in natural language to generate,
edit or compose images, video, graphics, physically modeled worlds, music
and sound using NEX locally. The assistant invokes stable jobs or writes
editable, reproducible NEX programs as needed; the user should not need
to learn NEX, write code, or buy a separate generation subscription.
The assistant must actually have tool access to the runtime. Local
compute and model licenses remain real constraints. See [Creator Agent](CREATOR_AGENT.md)
for the experimental assistant-facing contract.
Aim toward the usefulness and visual fidelity of leading creative AI
services such as Seedance, Nano Banana and GPT Image, without requiring
their proprietary inference APIs. These are quality targets, not parity
claims. Do not reduce NEX to a wrapper around someone else's service or
a single model. Open code does not imply open model weights; respect
each asset's separate license and provenance.

## Architectural principles

- Keep the language, compiler, runtime and media/learning algorithms
  progressively self-hosted in NEX. Preserve independent external
  references and bootstrapping paths until replacements are proven.
- Use one explicit semantic scene and timeline representation for
  editable layers, geometry, materials, lighting, cameras, temporal
  state, audio and neural operators. Source, seeds, models and asset
  provenance should make the result reproducible by another developer.
- Combine procedural and physical synthesis with learned operators.
  Never substitute noise, interpolation or procedural work for a claim
  of photoreal text-to-image or learned text-to-video.
- Explore biologically inspired resource regulation: measure pressure,
  plan allocation before computing, reuse unchanged state, selectively
  recompute affected regions and recover from interruption. Test each
  idea against a simpler baseline; metaphor alone is not evidence.
- Target ordinary machines first (including Apple Silicon with 16 GB
  unified memory and external SSDs). Bound memory and I/O; add CPU SIMD
  and Metal paths with independently tested semantics. Hardware and
  training requirements remain real constraints.
- Agents should invoke documented stable, machine-readable job contracts
  with no-weight preflight, explicit budgets, predictable outputs,
  resumability, and clear failure reports. No mandatory proprietary API.
- Evaluate visual fidelity, prompt adherence, temporal consistency,
  edit preservation, audio synchronization, actual throughput and memory,
  separately from numerical equivalence. Use licensed test assets and
  published reproducible protocols, not selected showcase images.

## Execution order (current research track)

1. Keep the general-purpose language and released behavior stable:
   full CI, native bootstrap, historical corpus, distribution and
   physical Apple Silicon gates. Do not merge unfinished research.
2. Close original-weight 128px text-to-image and dual-context CFG
   parity; retain the actual PNG and exact-SHA reports. Increase steps
   and assess visible quality separately. The 64px two-step result is
   numerical evidence, not a recognizable scene.
3. Remove measured CPU/I/O bottlenecks and add bounded tiling, native
   persistence, explicit backend capabilities and measured Metal/SIMD.
   Scale to 256/512px only after shape and reference tests.
4. Generalize editable asset/scene jobs and controlled image editing,
   camera/motion, temporal state and synchronized sound. Prove temporal
   and physical invariants; then integrate licensed learned video/image
   architectures and small reproducible training experiments.
5. Build convenient installation, agent-facing documentation,
   reproducible examples and benchmarks. Evaluate newer open models
   on equal inputs and resources before making comparative claims.

The order is a prioritization, not a promise to finish in one session.
Update active evidence in the PR and the roadmap; keep this north star
stable unless the owner explicitly changes it.

## Handoff protocol

At the start of every new session, read this document, CLAUDE.md,
ROADMAP.md and the current PR's latest evidence. Inspect actual HEAD
and CI, do not restart completed jobs or guess that a queued check
passed. Preserve exact source/binary/weights/seed/job identity for
snapshots. Keep goldens and numerical tolerances unchanged unless a
separately justified specification change is reviewed. Report commits,
platform, measured results, pending gates and known limitations. Work
in coherent batches and prioritize closing blockers over accumulating
unvalidated features. No claim of autonomous background progress.

Current historical anchor: PR #55, intelligence/image-foundation.
The first integrated 64px original-weight parity result is documented
at 09b2d00: https://github.com/juanlop159/NEX/pull/55#issuecomment-7608562698.
Read the latest PR state rather than treating this anchor as current HEAD.
