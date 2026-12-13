# Open creative engine execution contract

Owner direction: an agent such as Claude, ChatGPT or Codex should author
and revise an audiovisual work through NEX, using an open implementation
and appropriately licensed assets. Seedance, GPT Image, Nano Banana and
Higgsfield are quality and workflow references, not required runtime
services. There is no verified superiority over these systems today.

## Independence is measured in layers

1. Procedural generation: geometry, materials, physical simulation,
   camera, timeline and compositing implemented in NEX. Report external
   assets separately from external generation engines.
2. Compatible learned models: execute documented architectures locally
   in NEX, using optional third-party checkpoints only under their own
   applicable licenses. Open weights are not automatically open-source
   software or unrestricted commercial-use assets. Record architecture,
   model revision, source, license, checksum, tokenizer, codec and
   any host dependency. No hidden remote generation calls.
3. Original learning: train NEX-owned parameters from initialization
   using authorized data, NEX-native operators and auditable training.
   Tiny synthetic learning experiments establish algorithmic correctness
   only. Larger model training requires real compute, data and evaluation.
4. Runtime/compiler: progressively replace bootstrap host dependencies
   with native NEX implementations. A NEX-authored graph executed by an
   optional Go/Accelerate host is not yet a pure self-hosted runtime.
   Independent test-only tools are not production inference dependencies.

## Parallel work, acceptance and next experiments

Codex Vision (#66) continues exact original-weight numerical parity,
Apple Silicon acceleration, profiling and longer trajectories. Keep
these measurements separate from original model training. The original
flow lane adds train/render separation, local weight persistence and
condition-controlled sequences. Next neural milestone: shared spatial
convolution with analytically checked backward gradients, multi-pixel
training, and spatial context; then learnable temporal operators and
text conditioning. Do not simply grow toy parameter count or add
unvalidated output modes. Keep the procedural mesh/rig and semantic
passes available for eventual conditioned learned refinement; this
integration has not yet been achieved.

Every major experiment requires a frozen source revision, declared
data/weight provenance, deterministic seeds, independent numerical
tests, output samples and reported resource costs. For quality,
evaluate held-out prompts and sequences at comparable resolution,
duration, editing scope and compute budgets. Use blinded human
comparisons and relevant measurable controls, including identity,
occlusion, camera adherence, detail, motion and temporal stability.
Do not equate exact numerical parity or training loss with perceived
quality. Do not compare a tiny synthetic fixture to a commercial
system and claim victory.

The ideal agent-facing end state is a reusable, editable scene/job
that can specify generation, assets, masks, controls, timeline and
local model configuration; reproducible render and edit steps; and
a validation report that records failed constraints. NEX should be
the creative implementation, not a thin wrapper around a proprietary
service. Keep optional compatibility separate from mandatory runtime
dependencies. See VISUAL_FRONTIER_TRACK.md and ORIGINAL_CONDITIONAL_FLOW.md.
