# Shared forward trajectory for motion and identity evaluation

The historical annotated-identity objective evaluates the free-sampled
paired clips twice: once for the RGB and motion objectives, then again
for identity appearance, reappearance and contrast. The new
`nir_loss_shared` route samples and decodes each clip once per bank
row. Both objective families read those same predicted RGB frames and
accepted latent states. Ground truth and track annotations never enter
the sampler. No change to temporal/identity weights, checkpoint format,
historical loss formulas or quality guards.

Separate decoder and trajectory adjoints remain intentional: they
preserve the returned nested base gradient and original accumulation
order, rather than replacing the base/identity gradients with an
unvalidated combined reverse pass. When identity weights are all zero,
the optimized function delegates to the historical function exactly.
Motion-disabled cases retain empty motion rows. The existing
`nir_loss` training default remains historical until full checkpoint
parity and native conformance pass.

For B paired bank rows and identity enabled, the reference invokes
4B free trajectories and 4B full decodes; shared invokes 2B of each.
This is a 50% reduction in those forward calls, not a guaranteed
50% reduction in elapsed training time. Backward calls are unchanged.
The shared route holds each pair's states and frames only for the
current row. No persistent cache or learned video quality claim.

## Actual Linux native evidence

Runtime: previously audited NEX 0.0.18, artifact 16726717902, binary
SHA-256 63c9bb650cb809fa8c646cfb023d44993959f96bfb0a50319e7a2f82cba2b854.
Exact Git blobs reconstructed for native execution:
- lib/neural_identity_rollout.nex 73fb738e4c98601211e13351c54ffdcde36a573b
- lib/neural_identity_correspondence.nex 1c8af6c579bb46c49056ede137558085f05e6eab
- lib/neural_motion_rollout.nex d13c938f0067fd57b5d9db3bc276da45c86cd09a
- lib/neural_motion_train.nex ed2f34b846c14fe8058215c1b37a36ed30a7dcc6
- lib/neural_motion_stencil.nex 51a450fe472dc4a5abcaf6f43862536e88ae80e3

A deliberately isolated linear analytical surrogate replaces only the
paired model/training dependency in a fresh temporary source tree.
The motion/identity objective implementations above are real NEX
production research sources. The surrogate's frame decoder is an
identity mapping and its velocity is linear and time-independent:
the two method selectors do not exercise actual distinct nonlinear
Euler/Heun trajectories. It exists to test the shared-forward
control flow, nested metrics, adjoint aggregation and call counts,
not to establish production transformer gradient correctness.

Both modes passed 32 configurations each (64 total): one/two bank
rows and steps, gradient on/off, four motion/identity weight switches,
and two method values. 2,488 exact scalar comparisons per mode,
4,976 total, including nested base/identity metrics and gradients.
Both directional guards accepted the identical results. Aggregate
forward calls 144 -> 96 per route across all configurations
(including identity-disabled controls); each active-identity case
halved both rollout and decode calls. Reverse and decoder-adjoint
counts did not change. No performance ratio is inferred from the
trace-instrumented surrogate.

The fixture NEX blobs match local execution:
- tests/fixtures/identity_shared_surrogate/paired_train.nex e584414d7247b46d7a6961eded20aa7096d9b4ec
- tests/fixtures/identity_shared_surrogate/check.nex c0eea2a3b92a6d9b26d1ce4bef11b2de2697932b

The committed reproduction harness copies the production sources into
a new temporary tree before substituting the explicitly marked fixture:

    python3 -Bu tests/neural_identity_shared_surrogate_check.py /absolute/nex

## Required production gate

The separate `tools/creator_identity_shared_check.nex` reads the actual
factorized model and token-training fixture. It requires exact
comparison of all nested outputs for Euler and Heun, motion/identity
toggle cases, evaluation-only and gradient routes, repeated noise
and unchanged quality decisions. It is invoked from the full
`tests/neural_identity_rollout_check.py` with the existing independent
finite-difference oracle. Both checks are configured in the motion CI.

The full checkpoint-backed gate has not been executed by the author.
No changes to main, trained-model promotion, goldens or tolerances.
No Rust comparison or pretrained motion/occlusion/identity quality
claim follows from the surrogate evidence.
