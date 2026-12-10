# Frontier research ledger: IMAGE / VIDEO

Research is separated from product claims. A working reference primitive
does not establish novelty, model quality or deployment readiness. Every
new direction must identify a baseline, falsifiable hypothesis, invariants,
negative controls and actual measured result. No historical golden or
numerical tolerance may be weakened to make a change pass.

## Current evidence and open bridges

| ID | Hypothesis / bridge | Evidence state | Acceptance / failure criterion |
|---|---|---|---|
| R01 | Range-backed neural kernels and activation lifetime scheduling reduce memory without changing FP64 results | Real-checkpoint hosted TAESD, BERT-Tiny, DDPM and 8x8 native U-Net evidence on earlier revisions | Same weights/inputs, original numerical and RGB gates; paired wall time, RSS and bytes read |
| R02 | Temporal causal decoder can emit frames with bounded history | Reference implemented, synthetic oracle pending | Exact batch/stream parity, ring wrap/reset; RSS vs frame count with fixed shape, no claim for denoiser memory |
| R03 | Error-controlled flow can allocate evaluations to difficult intervals | Reference implemented; fixed-step control preserved | Compare against high-accuracy integration over identical held-out latents; measure actual model calls and error; reject if no Pareto advantage |
| R04 | Explicit visibility and motion transport can preserve stable scene features | Reference implemented, analytic rain-scene fixture | Exact known-motion/occlusion controls; later measured learned flow/depth errors, temporal consistency and quality with/without transport |
| R05 | Coordinate-addressed noise allows deterministic tile scheduling and restart | Reference implemented; independent JS vs BigInt 4,132 exact states | Exact seed/index/partition parity within each runtime, period boundaries; measure wall time and allocation vs sequential |
| R06 | Orthogonal multiscale detail selection can expose a controllable reconstruction budget | Reference implemented; independent dyadic basis/SSE check | Exact fixture and mask oracle; later learned coefficient predictor vs dense predictor under equal total compute |
| R07 | Sparse region reconstruction and immutable edits can avoid dense materialisation | Reference implemented, including structural tile invalidation and selective refresh; 768 independent ROI values matched in formula reproduction | Exact dense/sparse parity, edit support locality, input unchanged, invalid payload refusal; measure memory/time vs full inverse for varying density/ROI |
| R08 | Compile-time tensor lifetime and device placement can exploit CPU/SSD/GPU jointly | Exact small DAG and pure vector executor independently validated in hosted/native QEMU; executable reordering witness added, physical memory and neural graph/device placement pending | Explicit memory budgets, no use-after-free, deterministic fallback, physical Apple Silicon measurements |
| R09 | Mixed precision with measured error bounds can assign precision per operator | Research proposal | Real-weight error/quality Pareto curves; reject silent overflow, unmeasured precision changes, and claims of universally safe quantisation |
| R10 | Persistent object state and newly synthesised disocclusions can improve learned video | Research proposal | Train a compatible architecture; compare with dense video baseline on held-out motion, identity, occlusion and camera trajectories |
| R11 | Native differentiable training and model architectures co-designed with NEX | Research proposal | Gradient check, training convergence, checkpoint reproducibility, licensed data, then quality comparisons |
| R12 | Device-native GPU kernels without a mandatory external neural runtime | Research proposal | CPU reference parity, reproducible Metal build and dispatch, physical timing/energy; record all external platform dependencies |

Known mathematics (Park-Miller, Haar, embedded Euler/Heun, bilinear
splatting) is not represented as invented here. The research contribution
to evaluate is their composition, scheduling and execution contract.

| R13 | Exact local neural dependency propagation can reuse clean activations while respecting global barriers | Reference mask propagation, partial 3x3 convolution independently validated; packed output and persistent single-layer state validated in three routes at detached 4a3f61c; two-layer local/global bridge and pixel-resolution session validated at 6b71cf8/b8c29ba; five-frame real-weight numerical parity at 7a4fa21, performance hypothesis failed; runtime memory intervention independently confirmed at 1ce52078 (4.225x paired single-layer sequence, exact outputs), phases at 8c7253e4; fixed-shape persistent residual DAG reference added, pending validation | Independent receptive-field and dense parity, negative controls for global operators, measured sparse vs dense total work and latency; no reuse with untracked dependencies |

## Benchmark protocol

1. Freeze code SHA, model revision, checkpoint/data hashes, seed and
   task specification. Record executable and platform identity.
2. Numerical conformance first. Keep independent references and negative
   cases. Separate hosted, native, emulated and GPU measurements.
3. Measure equal-work paired baselines, warm-up and steady state
   separately, peak RSS, latency, throughput, I/O and actual evaluations.
4. For future pretrained image/video systems, measure prompt fidelity,
   composition, text legibility, temporal consistency, identity,
   occlusions and camera motion with independent metrics and blinded
   human comparisons. Use matched tasks and disclose model access,
   output resolution, duration, settings and cost.
5. Report failures and tradeoffs. Do not call the system superior to
   proprietary frontier generators absent reproducible comparisons.
   No procedural fixture is a learned image/video quality result.

## Shared QA handoff

Use PR #55 as the durable audit queue. Post an exact SHA, changed
modules, commands and expected invariants. The independent reviewer
can reply with SHA, platform, actual commands, PASS/FAIL/BLOCKED,
artifact links/hashes, measured values and a minimal reproduction for
any discrepancy. No merge of main before both platforms and applicable
native gates pass for the candidate revision. Keep public comments
technical; do not include credentials or personal data.

New modules in this batch remain experimental until CI completes.
The independent JS formula experiments are not NEX-runtime execution.
