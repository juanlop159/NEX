# Spatiotemporal isolated evidence and Codex handoff

Parent: PR #88 55c3447f02e1051731fbbd18ba41430adbdf2876.
Frozen Linux AMD64 NEX 0.0.18, artifact 16617547341.
Archive checksum passed; executable SHA256:
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.
Local sources reconstructed in the unpacked runtime tree. Ten selected
critical source/oracle Git blob hashes were explicitly matched.
No clean build or full repository conformance is claimed.

Actual isolated execution:

- Four multi-channel convolution fixtures, both routes: 936 forward
  and input/weight-gradient values against direct-coordinate finite
  differences, maximum absolute error 5.269029657029023e-11.
  Exact text parity across run and interpret.
- Residual network: 31 gradient components each route, exact text
  parity, independent finite-difference error 2.457607197175332e-12.
- Eight updates, exact 31 learned weights and metrics across both
  routes. Eight updates are a parity test, not a convergence claim.
- 256 updates in run, held 3x4x4 sequence MSE 0.024870851751113223
  before training and 0.012739475173504052 afterward. Noisy input
  MSE 0.024178559567419548. Independent Python prediction reproduced
  final MSE within 2e-18. The 128-update interpret invocation exceeded
  the local 40-second deadline; no extended interpreter parity claim.
- Train once and load checkpoint, 3x8x8 RGB fixture:
  input MSE 0.028437860438292915, refined 0.014577005638856872;
  input frame-difference MSE 0.05539492022299112, refined
  0.025312860438292988. Independent NumPy RGB MSE agrees to rounding.
  The training fixture is grayscale; the demo replicates grayscale
  into RGB. This does not establish real-world color quality.
- Checkpoint SHA256 (run, seed 17, 256 updates):
  cd65e00be0bece299d6bdf74a8ba32e1386405531da05f707f6d5e30d25048a0.
- Masked refinement of 192 pixels: 64 selected, 128 preserved;
  verified against full refined versus original pixels. Three masked
  PNGs identical between run and interpret. Zero blend in run
  produced the original PNG bytes exactly.
- Four standalone attention fixtures, 658 values across routes,
  max absolute independent numerical discrepancy
  3.335629342182678e-11. Exact text parity, forbidden probabilities
  zero, all row sums within 1e-12 of one.

Two process-level regression scripts have been added and registered.
Their full combined executions, extra refusal cases and independent
RGB oracle checks remain to be run on the clean branch. The numerical
fixtures and focal output checks above were executed separately.

## Codex validation request

Check out this PR head in a separate worktree, not the active Vision
branch. Build using the existing documented NEX build and test steps.
Record exact source SHA, executable SHA, OS/arch and runtime version.
Run with the resulting executable:

    python3 tests/st_operator_check.py /absolute/path/to/nex
    python3 tests/st_refine_check.py /absolute/path/to/nex

For extended hosted parity run creator_st_probe.nex 1 256 separately
with run and interpret, compare output and report duration/RSS. If it
fails or times out, report the failing stage without changing tolerances.
Run full conformance on Linux and macOS ARM64 before integration.
Do not merge the stacked branch or modify default inference dispatch
without validating the parent stack. Test-only Python oracles are
not inference dependencies. No claim of frontier visual quality.
