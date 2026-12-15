# NEX Creator — assistant-facing alpha contract

The intended user is a creator or vibe coder, not a NEX programmer.
They describe an image or video in their assistant's chat; the assistant
translates that intent into a bounded local job, runs NEX, inspects the
actual artifact, and iterates. No proprietary generation API is required.
Local compute, storage and separately licensed model weights are still
required. A chat without local tool execution cannot run this workflow
directly; use an agent with access to the installed runtime or an
explicitly configured local bridge.

This is a source-branch candidate, not a released interface or MCP server.
The Python CLI is temporary orchestration over NEX inference, not a new
inference engine. The current backend is SD1.5 Vision, not a frontier model.
The modern joint-flow research stack is separate and is not automatically
selected. Do not claim parity with commercial services.

## Assistant procedure

Use the trusted reviewed checkout as ROOT. Run the following with Python
3.11+ on Linux or macOS. First obtain the verified NEX executable, pinned
weights and tokenizer as documented in CREATOR.md and the Vision guides.
Never automatically download them or install a tool. Never send the prompt,
reference material or output to another generation service.

```sh
python3 "$ROOT/tools/creator_agent.py" capabilities
python3 "$ROOT/tools/creator_agent.py" plan "$ROOT/examples/creator/agent-rain.json"
python3 "$ROOT/tools/creator_agent.py" probe "$ROOT/examples/creator/agent-rain.json" \
  --nex "$NEX" --weights "$WEIGHTS" --tokenizer "$TOKENIZER"
```

The capability catalog is static: it does not verify an installation.
Check the probe's inference_capabilities.available before running render.
The probe checks pinned assets and tokenization, not image generation.
Planning reports logical work, not a time or memory guarantee. A plan is
not an image. The existing ASCII tokenizer is restrictive: translate a
non-ASCII user prompt faithfully before constructing the request, and
do not imply exact multilingual model support.

```sh
python3 "$ROOT/tools/creator_agent.py" render "$ROOT/examples/creator/agent-rain.json" \
  --nex "$NEX" --weights "$WEIGHTS" --tokenizer "$TOKENIZER" --out "$GALLERY" \
  --max-steps 1
python3 "$ROOT/tools/creator_agent.py" status --out "$GALLERY"
python3 "$ROOT/tools/creator_agent.py" render "$ROOT/examples/creator/agent-rain.json" \
  --nex "$NEX" --weights "$WEIGHTS" --tokenizer "$TOKENIZER" --out "$GALLERY" \
  --resume --variants 2
```

Use a new gallery path for each changed creative request. Resume only
the identical normalized project and runtime/assets, with the same audit
policy. No arbitrary script, shell command or output path is accepted
inside the request. Output directories and trusted binary paths are
explicit CLI arguments chosen by the calling agent. Read the returned
variant states and actual PNG files: only a rendered variant has a
verified image. Integrity is not visual quality; inspect the result
against the user's brief before presenting it as successful. Do not
claim the smoke preset is a usable image.

The optional camera operation requires the user's acceptance of a
procedural animation rather than learned video:

```sh
python3 "$ROOT/tools/creator_agent.py" camera "$GALLERY" --variant image-01 \
  --preset push-in --seconds 2 --fps 12 --nex "$NEX" --out "$CLIP"
```

The output is a silent AVI camera move, not prompt-to-video. The CLI
refuses learned-video and image-edit requests instead of silently
downgrading them. It does not produce MP4, 4K or generated sound.
Future adapters should preserve explicit capability discovery, artifact
verification and reproducible project identity.

## Promotion gates

- Contract tests: python3 -B tests/creator_agent_check.py (synthetic
  launcher, refusal tests, delegated probe, canonical resume).
- Independently run capabilities/plan/probe/render/status with real
  pinned assets on Linux and Apple Silicon; report exact SHA and actual
  artifact hashes, wall and peak RSS. Use the smoke preset first, then
  the unchanged rain job for visual evaluation at the intended size.
- Preserve numerical parity and CI gates from the parent PR. No
  automatic quality, speed, native-runtime or commercial parity claim.
- Next: model-neutral registry, licensed full modern checkpoint loading,
  NEX-native orchestration, and a secure local assistant tool bridge.
