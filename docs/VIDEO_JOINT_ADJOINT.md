# Joint video training adjoint: shared forward and backward

The previous shared-forward route reuses accepted latent states and
decoded frames but still computes two reverse passes to preserve both
the base-only gradient and the total objective gradient. The new
`nir_loss_joint` experimental route combines terminal RGB covectors
before the decoder VJP and trajectory VJP. For a bank of B paired
rows, the total gradient is (G_base + G_identity/2)/B, where the
identity contribution is the sum of the two clip objectives.
Linearity of each VJP in its cotangent allows that weighted
combination to be propagated once per clip. Changing reduction order
can change binary64 rounding, so the joint gradient is compared
numerically, not asserted bit-identical.

All metrics, per-pair rows and quality guards retain their historical
contract. The explicitly named compact route omits the base-only
gradient (empty array at nested base[1]); the total gradient remains
at result[3]. Callers requiring the separate gradient must use the
reference or shared-forward route. Disabled identity delegates to
the historical objective and projects it into the compact view.
The historical training default remains unchanged. No annotations
or target pixels enter sampling.

With identity active and gradient enabled, each paired row requires
two instead of four forward trajectories, decodes, decoder VJPs and
trajectory VJPs. No combined timing, actual peak RSS, real video
generation quality or Rust speed claim follows from this call census.

## Executed native control evidence

Linux NEX 0.0.18 previously audited runtime, artifact 16726717902,
SHA-256 63c9bb650cb809fa8c646cfb023d44993959f96bfb0a50319e7a2f82cba2b854.
The exact tested production objective Git blob is
lib/neural_identity_rollout.nex a24167e8f652cc52e5d3f0546327b19a05eab912.
The existing motion/identity objective source blobs are unchanged
from VIDEO_SHARED_IDENTITY_ROLLOUT.md.

Linear isolated surrogate: executed run and interpret, 32 configurations
each, 2,392 scalar comparisons per route (exact metrics and bounded
gradient difference), maximum absolute gradient delta
1.6653345369377348e-16. Forward/decode calls 144 -> 96 and reverse/
decoder-VJP calls 72 -> 48 per route across all cases, including
disabled-identity and evaluation-only controls. The active-identity
cases halve each applicable call count. Test fixture Git blob:
tests/fixtures/identity_shared_surrogate/check_joint.nex
172f448cfc8d4ac062a8ad585b7ff18cf956975b.

Nonlinear isolated surrogate: a state-dependent diagonal quadratic
velocity and nonlinear decoder with independently derived analytic
adjoints. Distinct Euler and Heun updates are actually used, unlike
the earlier linear fixture. Exact executed fixture blobs:
- paired_train_nonlinear.nex c3a22be4e1bbb588817e7cee8fe0a2325a1bca13
- check_nonlinear.nex cb40ec8639fb6c3a244d68ab5f6e39f932b3ca57

The complete run matrix passed 16 configurations, 1,196 scalar
comparisons, max gradient delta 4.440892098500626e-16, and 48
central finite-difference checks at eps=1e-5, max absolute error
7.795014633771302e-11 (existing threshold 2e-7). Forward and reverse
calls 72 -> 48 across configurations. The complete interpret
matrix hit the author command time limit; it is not a pass. Two
representative interpret cases (one-row Heun, two-row Euler, both
objectives active) subsequently completed successfully, including
three parameter finite differences each, max error
7.795014633771302e-11. These controls substitute the paired model
dependency in an isolated temporary tree, not the actual transformer.

## Promotion and reproduction

    python3 -Bu tests/neural_identity_shared_surrogate_check.py /absolute/nex
    python3 -Bu tests/neural_identity_joint_nonlinear_check.py /absolute/nex --route run
    python3 -Bu tests/neural_identity_joint_nonlinear_check.py /absolute/nex --route interpret --quick

The committed host harnesses reproduce the native fixtures and call
census. The exact production checkpoint diagnostic now compares the
reference, shared-forward and compact joint VJPs, retains the nested
guard metrics and checks the joint parameter gradient against the
independent full-trajectory finite-difference oracle. Motion CI
includes both surrogate tests and the production test. Full current
candidate CI, production transformer parity, real learned video
quality and competitive Rust timing are still pending. No stable
backend, tolerance, golden or main change.
