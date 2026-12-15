# Working with NEX

Read [docs/DIRECTION.md](docs/DIRECTION.md) first for the owner-defined
long-term direction and handoff protocol. It applies across assistants,
chats and development branches; verify the current evidence separately.

NEX is an experimental programming language, not a cloud image/video
service. Read the repository version and matching documentation before
writing a program. New source features may not exist in a downloaded
release. Do not assume that `nex doctor` proves every feature exists.

For creator jobs, start with [docs/CREATOR.md](docs/CREATOR.md) and
[docs/STUDIO.md](docs/STUDIO.md). Use only the documented fields, functions
and CLI commands. Start at modest resolution, preview a specific frame,
and use the manifest's actual fps/frame count for export. Save every
version in a fresh job folder. Use trusted local assets and explicit
consent before installing anything or downloading large models.
Do not overwrite the user's originals, disable security protections,
send assets to external services, or invent unsupported features.

Procedural STUDIO video and the experimental unconditional learned
CIFAR10 sampler are different routes. Neither implements photoreal
prompt-to-video. STUDIO and the AVI encoder currently require the hosted
runtime. The native VM does not provide those host kernels. Python
oracles are development tests, not inference dependencies.

For compiler/runtime changes, keep existing numerical tolerances and
historical goldens, add independent tests, report actual SHA and platform,
and do not merge unvalidated research branches or label unexecuted tests
as passing. See [docs/ADAPTIVE_EXECUTION.md](docs/ADAPTIVE_EXECUTION.md).

For a photo/cutout camera shot, see the layered camera section of docs/CREATOR.md. Do not claim depth estimation or motion synthesis. Longer CIFAR10 sampling is a separate unconditional 32x32 experiment; it may take many minutes and must not be represented as a photoreal model.

For the supplied-depth route, optional harmonic completion is classical interpolation and does not create correct hidden surfaces. The separate masked CIFAR10 experiment is 32x32 and uses the full U-Net; never market it as high-resolution inpainting or a replacement for a production generator.

The original-weight 64px two-step Creator route passed numerical/RGB parity at 09b2d00, but produced an abstract/blurry image. ASCII prompts, 128px and CFG routes are experimental; check exact-SHA evidence before claiming support or quality. Keep checkpoint hashes/licensing separate; no redistributed weights. See docs/CREATOR.md.

For natural-language multimedia jobs, use [the experimental Creator Agent contract](docs/CREATOR_AGENT.md) where present in the reviewed source. The user need not write NEX; inspect capabilities, plan, probe, run, and verify actual artifacts. Do not substitute procedural animation for requested learned video without explicit acceptance. No external generation API fallback.

## Assistant execution target

The user device is a client, not the required inference host. Follow the
execution-location contract in docs/DIRECTION.md: prefer authorized
assistant-hosted/headless compute or a configured worker for generation.
Local MCP and M4 tests are optional deployment routes, not prerequisites
for the user or ceilings on model quality. Never infer that a provider
chat has arbitrary runtime, GPU, or internal generation access. Report
actual executor support, compute limits, asset licenses and artifacts.
