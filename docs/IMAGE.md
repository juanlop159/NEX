# IMAGE — generative reference foundations (experimental)

This is an additive research branch after SPACE 2 (0.0.18), not a release. It does not change the compiler, native ABI, existing graphics/audio interfaces, or release artifacts. Everything in the added inference/training library is NEX source; the existing VM, math and PNG built-ins remain the execution substrate. The scalar implementation is an oracle, not a fast native tensor engine.

## What is implemented

- `lib/tensor.nex`: row-major matrix multiplication, per-row affine layer normalisation (population variance), numerically shifted rectangular single-head cross-attention with O(keys) score scratch, HWC stride-one zero-padded convolution (cross-correlation). Explicit dimensions, work limits, numeric-domain checks. No broadcasting, gradients, mixed precision, GPU kernels or generic tensor objects.
- `lib/image_model.nex`: reproducible Park–Miller/Box–Muller noise, forward noising, deterministic DDIM reverse step with cumulative alpha-bar and x0 prediction, classifier-free guidance combination, independent per-coordinate ridge regression and prediction. All operations allocate new outputs. Noise is not cryptographically secure. Guidance is a numerical primitive, not evidence of a trained unconditional model.
- `examples/image_lab.nex`: fits separate, tiny affine denoisers for two classes at four noise levels from synthetic training pairs; samples from Gaussian noise with the learned coefficients; writes a 256 × 128 PNG showing two enlarged 8 × 8 outputs. The sampler does not use the clean pattern generator. It is a deliberately limited regression baseline, **not** a text-to-image system, and has no meaningful diversity or generalisation beyond the two synthetic distributions. The reported held-out MSE tests different noise seeds and amplitudes within those distributions, not new concepts.
- `tests/image_foundation.nex`: hand-calculated matrix, layer norm, attention, convolution, PRNG and diffusion identities plus a regression fixture and held-out prediction. The existing test script invokes both execution paths; the experiment is also invoked and the PNG checked for existence. Nine invalid-input selectors are checked on both paths; an optional standard-library Python oracle independently solves the affine normal equations, expands DDIM algebraically, compares the measured held-out MSE and checks PNG dimensions. Python is a test oracle only.

## Reproduce

From a checkout with the current platform executable:

```sh
nex run tests/image_foundation.nex
nex interpret tests/image_foundation.nex
nex run examples/image_lab.nex
```

## Mathematical contract

Forward: x_t = sqrt(a_t) x_0 + sqrt(1-a_t) epsilon, for cumulative a_t in (0,1].
Reverse DDIM, eta=0: epsilon_hat = (x_t - sqrt(a_t) x0_hat)/sqrt(1-a_t);
x_s = sqrt(a_s) x0_hat + sqrt(1-a_s) epsilon_hat, where a_t < a_s <= 1.
At a_s=1 the result is x0_hat. The terminal Gaussian approximation in the example uses a_t=0.04, not exactly zero. No scheduler claims are made about another model's parameterisation.

## Next implementation gates

1. Differential oracle and mutation checks against an independent implementation; invalid-shape and numerical-domain cases; verify on Linux and Apple Silicon, record actual results. No speed claim without measurements.
2. Model ABI: typed f32/f16/bf16 buffers, bounded shapes/strides and storage lifetimes, validated safetensors reader (lengths, offsets, overlap, dtype, truncation), deterministic small checkpoint fixtures.
3. Implement one publicly documented open-weight image model end to end (tokenizer, text encoder, conditioning, denoiser, decoder, model-specific scheduler); verify intermediate activations and decoded output against a reference using exactly the same weights and inputs. Check model license before distribution. No proprietary weights or external inference API.
4. Port verified hot kernels to native ARM64 and a Metal backend; tile/fuse attention and matrix multiplication, plan peak resident memory, measure 16 GB Apple Silicon throughput and quality. SSD streaming is a capacity option, not a guarantee of speed.
5. Connect learned image generation to STUDIO/VECTOR for exact lettering, editable geometry, compositing and masked edits; demonstrate with controlled typography and reference-image fidelity tests. A language/runtime alone cannot establish frontier visual quality: model weights, data, training and evaluation are required.

Do not describe this experiment as GPT Image or as a replacement for a production image model.

## Native conformance and baseline policy

The pre-existing native VM corpus is guarded by exact historical golden hashes. IMAGE examples and fixtures have explicit selectors, file inputs and independent numerical oracles, so they are enumerated in a separate mandatory suite in `tests/image_native_check.py`. It is invoked from the same native conformance gate, executes through the actual Go-free nexvm, checks all registered sources, exercises negative inputs, constructs actual binary checkpoints, and compares the generated PNG pixels and scalar outputs against independent references. No historic golden is changed; the old corpus remains checked exactly. The hosted suite continues to exercise both `run` and `interpret`. New oracle programs must be explicitly registered in both lists; the check refuses missing registrations or files. This change does not certify the suite until CI has completed.

## Adaptive execution research

The incremental reference DAG is fixed shape HWC, single input, up to 16
topologically ordered nodes, with 3x3 convolution, ReLU, add and spatial
GroupNorm. These are reference experiments, not a claim of full-network
incremental inference or an accelerator replacement.

- `nig_live_compile` constructs a private parameter/graph descriptor without
  constructing persistent activations. `nig_live_plan` traces only ancestors
  of a requested output, records the last consumer of each live activation,
  and predicts a peak number of logical slots. `nig_live_run` releases its
  own list references at last use. Its explicit byte cap counts logical
  activation payload (including input and output at their coexistence);
  it does not cap allocator metadata, GC retention, kernel workspace,
  external references or process RSS. Existing validation caps still apply.
- `nig_cache_plan` / `nig_open_budget` instead bound retained numeric-array
  payload of a single persistent graph state, including private session
  snapshots and weights. This is a different budget from live slots.
- `nig_update_local` propagates exact numeric output changes through
  pointwise operations. If ReLU or a residual sum cancels changes, later
  consumers see no invalidation. GroupNorm retains the conservative global
  barrier. The original `nig_update` remains available.
- `nig_update_calibrated` takes an explicit per-node cutoff in selected
  output positions. If support reaches the cutoff, a compatible runtime
  can rebuild contiguous convolution rows rather than gather and scatter.
  Returned work counts actual computed positions, not just dirty support.
  No automatic crossover or hardware-independent threshold is claimed.
- `nig_update_grouped` is an additional opt-in experiment that invalidates
  GroupNorm by channel group, preserves each group's scalar reduction order,
  and reports evaluated groups in a fourth result field. Spatial work
  remains full if any group changes; full mixing convolutions may invalidate
  every group. No speedup is claimed without measurement.

Focused tests are invoked through `tests/incremental_graph_check.py` and
`tests/pixel_conv_session_check.py` in hosted and native conformance.
The independent real-weight comparison is opt-in:
```sh
python3 tests/cifar_residual_policies.py --weights /path/ddpm-cifar10.safetensors \
  --nex /path/nex --cutoff1 128 --cutoff2 128 --report /tmp/policies.json
```
It uses original 32-channel slices at 16x16, independent PyTorch FP64 outputs,
a fresh session per trial, three paired baseline comparisons per candidate,
and an all-changing workload. Neither thresholds nor performance are
validated by the implementation alone. See [ADAPTIVE_EXECUTION.md](ADAPTIVE_EXECUTION.md)
for falsifiable research directions and acceptance gates.
