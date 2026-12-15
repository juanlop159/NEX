# Local MCP assistant bridge (experimental)

This optional stdio adapter exposes the Creator Agent workflow to a
tool-capable local assistant. It implements a small handshake-era MCP
subset (2025-11-25 and selected earlier revisions), not the full protocol.
See https://modelcontextprotocol.io/specification/2025-11-25 for the
transport and tool conventions. It is not a cloud connector or a public
server, and compatibility with individual clients must be tested.

## Configure on a trusted machine

Use a reviewed checkout and the verified executable and pinned model
assets described in CREATOR_AGENT.md. Create a private, dedicated job
directory (not a shared folder). Set the assistant's local stdio server
command to an installed Python 3.11+ interpreter, with arguments:

```text
/absolute/NEX/tools/creator_mcp.py
--workspace /absolute/private/nex-jobs
--nex /absolute/verified/nex-vision
--weights /absolute/verified/weights
--tokenizer /absolute/verified/tokenizer
```

The command and paths are controlled by the local operator, not by the
assistant. The bridge does not install or download anything, open a
network listener, or call a remote generation API. It is a temporary
Python adapter around the existing hosted NEX engine. The operating
system account and private workspace are the security boundary; this
is not a sandbox for hostile concurrent filesystem writers. Never run
it with elevated privileges or expose it over the network. The model
host may see tool results; do not assume the assistant itself is offline.

By default, only capability, plan, probe and status tools are exposed.
After reviewing actual compute requirements, an operator may opt in
by adding --allow-render to the launch arguments. Still obtain the user's
permission for expensive generation. A tool call can block for a long
time; the server is synchronous and has no negotiated cancellation,
progress, task or background execution support.

## Agent interaction

1. Call nex_capabilities and nex_plan with an image request using schema
   nex-creator-agent/1, kind image, ASCII prompt, negative prompt, preset
   and one to four seeds. Treat the capability catalog as static.
2. Call nex_probe, check inference_capabilities.available and the actual
   tokenizer counts. Do not confuse probe success with generation.
3. If locally enabled and approved, call nex_render_step with the same
   request, a simple job identifier and resume=false on the first call.
   Each call advances at most one denoising step in one variant (which
   includes preparation and final decoding costs). Subsequent calls use
   resume=true; changed requests require a new identifier. Recheck state
   after interruption instead of assuming success.
4. nex_status verifies the stored gallery and returns actual local PNG
   paths only for rendered variants. A host must separately be able to
   access and inspect those paths; MCP text results do not transfer files
   to a remote chat or provide an image preview by default.
   With separate operator opt-in --allow-preview, nex_preview returns
   an MCP image content block for one rendered variant, after rechecking
   the PNG hash. This transfers the image to the assistant host, which
   may process it remotely. Obtain user permission for private assets.
   The preview limit is 2 MiB PNG (before base64); no arbitrary file
   read is exposed.
5. Ask the user before a quality/compute trade-off or fallback. This
   bridge refuses learned video and editing; no silent procedural
   alternative. There is no generated MP4 or production-quality claim.

The private workspace must already exist. Jobs are single relative
identifiers, not arbitrary paths. The binary, model and tokenizer paths
cannot be changed by a tool call. Use fresh directories and do not edit
gallery contents concurrently. Requests are bounded to 32 KiB stdio
records and the existing 8 KiB project contract. Oversized stdio input
closes the connection; the client must reconnect. Progress from NEX goes
to stderr, not the JSON-RPC stream. No shell is invoked by the adapter.

## Validation

Run python3 -B tests/creator_mcp_check.py. This exercises the wire framing,
initialization, opt-in gates, exact PNG preview, corruption and path refusals, and synthetic render/resume
through the existing gallery code. It does not validate a real MCP host,
actual checkpoint inference, client timeout behavior or visual quality.
Independently run a real pinned-weight smoke via the protocol, compare
with the direct Creator PNG, verify client compatibility on macOS/Linux,
and review the threat model before publishing installation instructions
for specific clients.
