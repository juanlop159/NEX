# NEX — long-term engineering direction

Owner-defined direction, recorded 2026-12-11. This is an enduring design
contract, not a claim of delivered capabilities or a release schedule.

## North star

NEX is a general-purpose open-source language and computational platform.
Develop it so a user can ask an assistant in natural language to generate,
edit or compose images, video, graphics, physically modeled worlds, music
and sound using NEX in the assistant's authorized execution environment.
The assistant invokes stable jobs or writes editable, reproducible NEX
programs as needed. Users should not need to learn NEX, write code,
install model weights, own powerful hardware, or buy a separate creative
AI subscription. The primary target is assistant-hosted/cloud execution;
local execution is optional, not a prerequisite or product ceiling.
An assistant must actually have access to an authorized runtime, model
assets and compute. Open-source software does not create free GPU time
or override provider sandbox, installation, storage or network limits.
Aim toward the usefulness and visual fidelity of leading creative AI
services such as Seedance, Nano Banana and GPT Image, without requiring
their proprietary inference APIs. These are quality targets, not parity
claims. Do not reduce NEX to a wrapper around someone else's service or
a single model. Open code does not imply open model weights; respect
each asset's separate license and provenance.

## Binding product and engineering rules (owner clarification, 2026-12-15)

These rules apply to every contributor and coding assistant (Claude, ChatGPT,
Codex, Kalel and future agents), regardless of branch or chat history.

1. The user is a creator or vibe coder, not necessarily a programmer.
   The target experience is a natural-language creative request to their
   existing assistant, followed by actual files generated using NEX. Writing
   NEX, understanding tensors, selecting samplers or manually managing
   intermediate frames must not be a mandatory user task.
2. Treat Seedance, Nano Banana, GPT Images and Higgsfield as competitive
   creative-quality targets, not required providers or current parity.
   No mandatory paid generation membership, proprietary inference API,
   silent remote fallback, or credit-based NEX service. Compute, storage, asset acquisition and existing assistant costs still
   exist wherever execution occurs.
3. NEX remains a general-purpose Apache-2.0 language and computational
   platform. Do not reduce it to an API wrapper or abandon self-hosting.
   Temporary host code and independent oracles are allowed with explicit
   boundaries, a migration path and no false claim of native execution.
4. Build provider-neutral, execution-location-independent assistant tools with discovery,
   validated jobs, resource estimates, resumability, artifact checks,
   actual previews, iteration and explicit consent for costly or
   destructive actions. Prefer the assistant's own authorized compute
   environment or an approved remote worker; local MCP remains optional.
   A chat without runtime access must say so.
5. Separate true learned image/video synthesis, physical simulation,
   compositing, procedural camera animation, editing and audio. Never
   silently substitute one for another. Require real licensed checkpoint
   inference, prompt adherence, identity preservation, motion/occlusion,
   spatial and temporal consistency, usable export and measured latency.
6. Prioritize making one end-to-end image workflow genuinely useful,
   then expand modern model coverage, learned editing, learned video,
   audio and high-resolution output. Keep research tracks parallel when
   helpful; close the evidence gates, do not optimize commit counts.
7. Do not use the end user's device as a creative capability ceiling.
   Target scalable assistant-hosted execution across CPU, GPU and remote
   workers. Measure actual executor RAM/VRAM, I/O and throughput.
   M4/16 GB is an optional local efficiency test, not a required target
   for every model, benchmark or feature. Never promise free compute.
8. Before calling a feature usable, provide repeatable installation,
   supported execution environments, license/provenance, exact version, actual file
   outputs and independent visual/numerical evidence. No simulated
   benchmark or cherry-picked showcase may replace these gates.
9. Preserve stable main behavior, historical goldens and tolerance
   contracts. Keep unvalidated code in draft PRs; no bypass of CI.
   Record limitations and the next concrete blockers in the PR.
10. Do not silently change this direction. Only the owner can revise
    the product goal. New sessions must read this file first and use
    GitHub evidence rather than relying on chat memory.

## Execution location and assistant interoperability (owner clarification, 2026-12-15)

The product is an assistant-native creative engine, not a desktop app
that requires the user's machine to perform inference. A phone or weak
computer may submit a request and receive artifacts while NEX runs on
authorized provider compute or another configured worker. The execution
host, not the client device, determines resource capacity.

- Primary: headless, noninteractive, portable NEX runtime callable from
  assistant code tools, sandboxed terminals, or approved managed workers.
  Supply versioned commands and machine-readable manifests; keep local
  MCP as an optional transport, not the architecture itself.
- Secondary: self-hosted local and private deployments, including low
  memory machines. Retain efficiency work and deterministic fallback
  where feasible, but never downgrade generation silently.
- Provide an executor capability probe (OS/architecture, runtime version,
  accelerators, available memory/storage, time limits and model access).
  Select a supported route explicitly; reject unsupported requests
  rather than assume the user's device must run them.
- Define a portable request/result contract, immutable asset identities,
  license-aware provisioning, explicit budgets, resumable checkpoints,
  validated outputs (PNG, video, audio), and artifact delivery to the
  assistant/user. Separate control plane from execution and storage.
- Support CPU and GPU backends with measured correctness, throughput and
  resource usage; prioritize headless Linux and scalable accelerator
  execution for high-quality workloads. Keep Apple Silicon tests for
  optional native support, not as the global research bottleneck.
- No claim that ChatGPT, Claude, Gemini or Grok can install or run NEX
  in every chat or plan. Provider permissions, tool capabilities, model
  asset size, runtime timeouts and accelerator availability vary. Do not
  bypass restrictions, assume access to internal image-generation
  systems, or promise unlimited free inference. Integrate through
  documented allowed tools, portable runtime or explicitly authorized
  workers; keep deployment provider-neutral and avoid mandatory NEX
  subscriptions or proprietary creative inference APIs.
- Validate actual assistant-to-worker-to-artifact paths independently
  of local desktop workflows, including a weak-client test, and record
  which executor/client is genuinely supported. Do not assert parity
  with leading commercial models until independent quality evidence.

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
- Target portable, scalable execution in assistant environments first.
  Provide headless Linux CPU/GPU and accelerator paths, optional Apple
  Silicon and Windows/local paths, and portable jobs independent of
  the user's device. Optimize CPU SIMD, Metal and GPU kernels using
  measured semantics; training and inference compute remain constraints.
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
   applicable platform gates. Do not merge unfinished research.
2. Close original-weight 128px text-to-image and dual-context CFG
   parity; retain the actual PNG and exact-SHA reports. Increase steps
   and assess visible quality separately. The 64px two-step result is
   numerical evidence, not a recognizable scene.
3. Remove measured CPU/I/O bottlenecks and add bounded tiling, native
   persistence, backend capabilities, measured acceleration and hosted
   execution. Increase resolution on suitable workers after shape and
   reference tests; do not constrain quality to a local machine.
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
