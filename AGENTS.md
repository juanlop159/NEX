# Agent instructions for NEX

Read [docs/DIRECTION.md](docs/DIRECTION.md) before changing the project.
Follow [CLAUDE.md](CLAUDE.md) for implementation and validation conventions,
and [ROADMAP.md](ROADMAP.md) for measurable gates. Inspect current branch,
commit, CI and latest independent audit before resuming work. The enduring
direction is owner-defined; do not silently replace it with a different goal.

## Assistant execution target

The user device is a client, not the required inference host. Follow the
execution-location contract in docs/DIRECTION.md: prefer authorized
assistant-hosted/headless compute or a configured worker for generation.
Local MCP and M4 tests are optional deployment routes, not prerequisites
for the user or ceilings on model quality. Never infer that a provider
chat has arbitrary runtime, GPU, or internal generation access. Report
actual executor support, compute limits, asset licenses and artifacts.
