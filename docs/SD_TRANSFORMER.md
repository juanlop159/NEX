# Stable Diffusion conditioned spatial transformer

The first original-layout BasicTransformerBlock reference includes
pre-LayerNorm, bidirectional self-attention, context cross-attention
and GEGLU (value times exact GELU of gate), with residuals. Bias-free
Q/K/V projections, original output projection names and [out,in]
weights. Spatial wrapper uses HWC, GroupNorm epsilon 1e-6, 1x1
Conv2d projection in/out, and an outer residual. SD1.5 config uses
8 attention heads (legacy attention_head_dim field), context width 768,
channels 320/640/1280/1280. The first spatial gate uses 320 channels.

Weights are read in output blocks; query rows are split independently
without dropping keys. There are caps on resident arrays, products and
attention work. Full 64x64 latent resolution is NOT currently supported
by these bounded reference kernels. GEGLU's combined projected activation
must fit the array cap. No speed improvement or complete denoiser claim.

The strict generic Safetensors reader keeps its previous 64 KiB
header limit and float-only schema. nss_open explicitly opts into a
256 KiB header limit, still float-only; legacy CLIP I64 is a different
mode. No arbitrary offsets or new decoding types.

Original model file (separate CreativeML Open RAIL-M license):
[FP16 U-Net, 1.72 GB](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/f03de327dd89b501a01da37fc5240cf4fdba85a1/unet/diffusion_pytorch_model.fp16.safetensors).
SHA-256 c83908253f9a64d08c25fc90874c9c8aef9a329ce1ca5fb909d73b0c83d1ea21.
Download independently and verify before execution. The test compares
two 2x2 feature maps (same input, one changed context value) against
independent torch FP64, 2,560 outputs, with original weights.

```sh
python3 tests/sd15_spatial_check.py --weights /tmp/sd15-unet.safetensors \
  --nex bin/nex-linux-amd64 --report /tmp/sd15-spatial-report.json
```

No model file redistributed; PyTorch is solely an oracle dependency.
Synthetic transformer fixture checks 24 values and chunk parity.
Real-weight test not yet executed. Not a full prompt-to-image pipeline.

## Timestep and residual block

lib/sd_resnet.nex adds original cosine-first timestep embedding (freq_shift=0), two time linear layers with SiLU, additive time-conditioned residual blocks and F16/BF16/F32 OIHW 3x3 convolutions in bounded output blocks. The synthetic 2x3 fixture uses distinct input/output channels, original checkpoint names, non-square dimensions, two timesteps and chunk parity. Its 70,000-byte padded header verifies the explicit large-reader mode while the generic mode refuses it; an oversized prefix is also refused. This is a bounded operator reference, not a full U-Net.

## Complete bounded topology

lib/sd_unet.nex connects the four SD1.5 down stages (two residual
blocks per stage, cross attention in the first three), the residual /
attention / residual middle and four up stages (three residual blocks
each, cross attention in the last three). Twelve skip tensors are
consumed in reverse order. SD downsampling is stride 2 padding 1,
distinct from the CIFAR asymmetric padding convention; the reference
retains even centers of the dense convolution, with extra work.
Upsampling is nearest-neighbor followed by learned convolution.

The public shape gate accepts square 8 or 16 latent sides, up to
77 explicit context tokens, and bounded widths. Individual array
and operation caps still apply. Neither a successful original-weight
complete pass nor support for 64x64 latents has been established.
The fixture has 686 synthetic original-layout tensors and reduced
widths 4/6/8/8, independent scalar reference, 32 stage records
per case and 256 final epsilon values over two contexts.

The original-weight gate reuses the pinned FP16 file, checks each
of the 686 tensors is consumed in the independent FP64 reference,
compares 32 stage records and 256 final epsilon values for each
8x8 case. It uses four synthetic context tokens and timestep 501.
Run one case first; a second context contrast is optional:

```sh
python3 tests/sd15_unet_check.py --weights /tmp/sd15-unet.safetensors \
  --nex bin/nex-linux-amd64 --report /tmp/sd15-unet-report.json
```

A successful run would establish a small-latent epsilon prediction,
not prompt-to-image, image quality, a complete trajectory or speed.
The oracle streams tensors via safetensors and torch test-only code.
The NEX implementation uses its own range-backed session. No full
original-weight run executed by the developer.

## Bounded latent trajectory and guidance

lib/sd_sampler.nex couples the complete small-latent topology with
the scaled-linear DDIM implementation. It supports unequal positive
and negative context lengths, exact scale-0 and scale-1 single-model
routes and two-model CFG for other scales. Trace stores timestep,
previous timestep, model calls, first and last latent, not the full
activation graph. The two-step synthetic tests use the same 686-tensor
reduced-width fixture with independent scalar model plus scheduler,
three guidance settings 0/1/2, 417 output/metadata values and three
refusals. The earlier complete-graph fixture defaults remain unchanged.
Real-weight trajectory and image output remain pending. See
[Creator](CREATOR.md#experimental-sd15-explicit-token-job-unvalidated-real-pipeline).

## Job-local exact cross-attention reuse

nsg_sample_cached adds an explicit total logical FP64 K/V byte
budget (0..64 MiB). Context projections in the 16 spatial
transformers are invariant over denoising steps for the same
checkpoint and context; self-attention and visual queries are
still recomputed. The sampler creates fresh private per-layer
slots for each active context at job start, fills selected slots
lazily on the first pass, and never persists them across jobs.
Treat model files and context arrays as immutable for the entire
call. Low-level cache arguments are internal, not an untrusted
cache serialization interface.

Budget is split equally between positive/negative contexts when
both are used; guidance 0 or 1 gives the active branch all of it.
For each branch the policy scans layers in execution order, keeps
a pair when it fits, and otherwise recomputes it. Logical cost
is 16*context_tokens*channels bytes per pair. There is no
approximation and no change to the attention span. The plan does
not include scratch, allocator overhead or other RSS. The old
nsg_sample is a zero-budget wrapper with its three-element result
preserved; the cached route returns an extra telemetry array
[logical bytes, retained pairs, avoided K/V pair projections].
Actual slot population is checked after the trajectory.

For original widths the sum over all spatial blocks is 12,480.
At 77 tokens, complete one-context cache is 15,375,360 bytes
(14.66 MiB); two contexts are 30,750,720 bytes (29.33 MiB).
For 20 steps, full cache avoids 304 K/V pair projections per
branch, not 304 entire U-Net passes. These are analytical counts,
not measured speed or memory savings. The synthetic oracle checks
exact cached/uncached trajectories and traces for partial and
full budgets, CFG endpoints, changed context in a new job,
independent budget accounting and three invalid budgets. Real
weight A/B measurement is required before enabling this by default.

A separate paired A/B gate uses the original 320-channel spatial
block with 77 synthetic context tokens and distinct 2x2 visual
inputs per pass. It warms both routes, alternates fresh-process
order, requires byte-identical serialized output, reports time/RSS
and paired ratios (no performance threshold). It retains 394,240
logical bytes and avoids repeats-1 K/V pairs for that one block.

```sh
python3 tests/sd15_kv_ab.py --weights /tmp/sd15-unet.safetensors \
  --nex bin/nex-linux-amd64 --report /tmp/sd15-kv-ab.json
```

The original numerical block gate remains separate. This A/B has
not been executed by the developer and is not whole-network speed.

## Exact selected stride-two and original-orientation projections

The SD stride-two padding-1 convolution now requests only centers
(2y,2x), using the existing selected-position primitive or a pure NEX
scalar fallback. The old dense-and-gather implementation remains
as nsu_down_reference. For even h,w this evaluates one quarter
of the output positions; boundary work and loading overhead mean
this is not a 4x wall-time claim. F16/BF16/F32 range loading and
the original bias-first, ky/kx/channel accumulation order are
preserved. The 8x6 synthetic fixture compares all 48 outputs
exactly to the dense and independent stride-two paths.

For short contexts, the identity X W^T = (W X^T)^T avoids transposing
every original [out,in] weight block: ne_oi_project transposes
the input once, computes with the original weight block, and
writes the output in its original layout with bias added after
the dot product. The dot sum order remains ascending input index.
CLIP and SD linear routes choose this when rows<=128 and rows<=dout;
otherwise keep the original route. This is a structural memory
and copy-work choice, not a measured performance guarantee.
Independent tests use asymmetric dimensions, bias/no-bias and 1x1
conv schema, 63 exact values and old-route/chunk parity.

Optional real-weight paired benchmark (three independent routes):
```sh
python3 tests/sd15_kernel_ab.py --clip /tmp/clip-sd15.safetensors \
  --unet /tmp/sd15-unet.safetensors --nex bin/nex-linux-amd64 \
  --report /tmp/sd15-kernel-ab.json
```
Routes 0/1/2: CLIP first FFN projection (77x768 to 77x3072),
SD first cross-attention K (77x768 to 77x320), and SD first
stride-two 8x8x320 convolution (4x4x320 output).
Both pinned hashes verified; original and candidate output
serialization must be identical, with independent PyTorch FP64
comparison. Warmup and alternating fresh-process measurements
include serialization; not end-to-end speed. No test run claimed yet.

## Stage-level full U-Net diagnostic

The normal route remains silent and does not read clocks. Diagnostic
mode emits a STAGE record after every completed one of 32 stages:
ordinal, activation count, elapsed interval seconds. The full original
FP16 U-Net gate can now preserve those records and partial log on a
runtime failure or timeout, without calling an incomplete run a pass:

```sh
python3 tests/sd15_unet_live.py --weights /tmp/sd15-unet.safetensors \
  --nex bin/nex-linux-amd64 --log /tmp/sd15-live.log \
  --report /tmp/sd15-live.json
```

The independent reference completes first; the log and report are new
files. Inspect the log during a long run for the last completed stage.
Diagnostic timing includes runtime and tracing overhead; it is not
a controlled benchmark and does not report RSS. An incomplete job
records status and completed stages, exits nonzero. The prior
full-weight oracle remains unchanged for the default route.
The hosted synthetic profile fixture checks all 64 stage events
and 448 numerical values across two cases; native regular path
remains separately covered. No full-weight pass asserted yet.

## Row-bounded feed-forward activations

nsx_geglu_rows retains only a selected independent row tile's
combined value/gate projection and gated features. Default nsx_geglu
uses the whole row set when it fits, otherwise limits the tile
to floor(1048576/(2*hidden)). The full-layer 2-billion-product
projection cap remains, as do input/output and other operator caps.
No approximation or cross-row dependency is introduced. The
tradeoff is repeated weight reads for multiple row tiles, so this
is a memory-oriented fallback, not a speedup. The synthetic
seven-row fixture checks tile sizes 1/3/7 exactly, all 28 independent
values and three refusals. This does NOT enable 64x64 latent
resolution: other activation and attention caps remain.

### Measured interim result and conservative dispatch

Independent original-weight audit at 9b192f4
([log](https://github.com/juanlop159/NEX/pull/55#issuecomment-7605905885)):
266,304 values byte-identical across baseline/candidate and zero
maximum absolute error against independent FP64 for these inputs.
One warmed paired run per route, concurrent QA:
CLIP FC1 3.308 -> 2.017 s (1.640x),
SD K 2.029 -> 2.076 s (0.977x),
SD stride-two 3.424 -> 3.958 s (0.865x).
These are interim observations, not isolated multi-pair evidence.

Conservative default: keep the CLIP original-orientation short-context
candidate in this development branch, but restore original SD
linear and dense downsample dispatch while isolated timings remain
pending. Explicit nsx_linear_oi and nsu_down_selected preserve the
experimental routes and all their dedicated tests/real-weight A/B.
The full original U-Net and actual render are still unverified;
previous local sessions disconnected without complete reports.
Do not treat a runner interruption as a numerical model failure.

## Restartable staged reference and diagnostic snapshots

lib/sd_journey.nex expresses the same uncached U-Net topology as
32 ordered instructions. A job-local state owns the stage cursor,
current activation, time embedding, skip stack/channel stack and
trace. It validates retained shapes and trace boundaries at each
requested cut. The existing monolithic route is unchanged.
Synthetic staged oracle checks 224 independent values and exact
monolithic parity at seven cuts; snapshot tests start fresh
processes and require identical final state after four cuts.
No durable snapshot of the K/V cache is included.

lib/sd_snapshot.nex restores a bounded JSON state and emits
round-trip-checked numeric stdout. It refuses malformed lengths
and shape metadata. The diagnostic harness performs local file
persistence because generic file writes are not available in the
current hosted NEX surface. All neural operations are in NEX;
Python is test-only orchestration and independent FP64 reference.

```sh
python3 tests/sd15_journey_resume.py --weights /tmp/sd15-unet.safetensors \
  --nex bin/nex-linux-amd64 --work /tmp/nex-sd15-job \
  --segment-stages 1 --stop-after 8
# Resume in the SAME dedicated directory with the same exact build and weights.
python3 tests/sd15_journey_resume.py --weights /tmp/sd15-unet.safetensors \
  --nex bin/nex-linux-amd64 --work /tmp/nex-sd15-job \
  --segment-stages 1 --stop-after 32
```

The harness atomically commits each completed segment to resume.json,
binds it to the exact source commit, binary hash, original checkpoint
hash and case, verifies the state hash on resume, and holds an
exclusive local job lock. Interrupted segments leave the preceding
checkpoint intact; logs remain for inspection. The hash protects
against accidental alteration, not hostile changes by a local writer.
Use a dedicated trusted local directory. Do not resume across
different builds or weights. A partial state is not a PASS.
Only after all 32 stages and the independent FP64 comparison
does report.json record a numerical pass. The harness is Linux/macOS
specific, test-only, and may add substantial process, parse and
serialization overhead; no performance or visual quality claim.
Actual original-weight staged execution is pending.

## Explicit staged 32-side work envelope (experimental)

The original static ledger identified four dense convolution work
guards at latent side 32: stages 24/28 upsample projections
(3,774,873,600 MAC upper bounds each) and stages 25/29 first
residual convolutions (2,831,155,200 each). Other modeled guards
are zero. The default 2B per-convolution guard and 8/16 shape
gate remain in the old APIs. The opt-in staged start/advance
functions accept a bounded explicit convolution limit up to 4B,
only sides 8/16/32, and require zero modeled violations and at
most 100B total dense MACs per prediction. All individual array,
weight block and primitive caps remain unchanged. This is an
explicit work-envelope admission policy, not a performance
optimization or a proof all backend limits are satisfied.
For original 32-side widths the static MAC upper bound remains
92.177B, not reduced by admission. Side 64 is refused.

```sh
"$NEX" run "$ROOT/tools/sd15_admit.nex" 32 77 4000000000
```

The command prints static admission and resource values without
model I/O. The legacy ledger's current_shape_allowed field still
refers to the old 8/16 entrypoints. The expanded route is only
the in-memory staged reference; no 32-side snapshot size policy,
sampler/Creator integration, original-weight run, or image
quality claim. Hosted test compares a complete reduced-width
32-side graph to a scalar independent oracle and the original
width admission ledger to the independent static reference.
Full native 32-side execution is not a gate yet.

## Experimental reusable patch-matrix convolution

lib/sd_conv_gemm.nex packs each HWC spatial neighborhood once, with
bias as the first GEMM product and the original ky/kx/ci reduction
order. It reuses packed row tiles across output weight blocks.
The original range-backed checkpoint loader and existing GEMM/blit
primitives are reused; no new backend or precision mode. The dense
patch matrix is limited to 1,048,576 values in total, each primitive
to 50M MACs and the whole padded layer to 2B MACs. Stride 1/2 with
padding 1 only. Unsupported shapes refuse; existing convolution
and default inference are unchanged. The oracle requires exact
kernel parity, exact dyadic outputs and independent non-dyadic
reference values. No speed or memory benefit claimed yet.

The separate lib/sd_linear_shared.nex candidate keeps the same original
projection math and output-channel blocking, but builds immutable query
row tiles once per layer and reuses them across weight blocks. If all
rows fit the primitive budget it uses the input array directly. Uses
existing bounded blit/GEMM and retains the reference default. Extra
packed activation values are bounded by the original input shape; no
new array or work cap. Tests cover tail tiles, bias-free linear and
bias-bearing 1x1 layouts. Performance is not measured yet.

### Original-weight paired timing gates

The existing sd15_kernel_ab.py now accepts additional explicit routes:
3 = original 8-side residual conv1, 4 = 16-side residual conv1,
5 = 16-side spatial proj_in, 6 = 77-position cross K projection.
The historical default sweep (0/1/2) is unchanged. New routes compare
reference against patch GEMM (3/4) or shared activation tiles (5/6).
Each requires exact serialized values before alternating paired fresh
process timings; independent FP64 tolerance remains unchanged. Record
peak RSS, wall times, platform and exact source/binary/checkpoint hashes.

```sh
python3 tests/sd15_kernel_ab.py --clip /tmp/clip-sd15.safetensors \
  --unet /tmp/sd15-unet.safetensors --nex bin/nex-linux-amd64 \
  --route 4 --pairs 3 --report /tmp/sd-patch-16-ab.json
```

Repeat for 3, 5 and 6 with unique report paths. Use isolated runs;
output serialization and process startup are included. No default
switch until exact parity and repeatable benefit are demonstrated.

### Static candidate work ledger

```sh
"$NEX" run "$ROOT/tools/sd15_kernel_plan.nex" 0 256 320 320 128
"$NEX" run "$ROOT/tools/sd15_kernel_plan.nex" 1 16 16 320 320 128 1
```

Route 0 takes rows, input/output width and output block. The eight
values are MACs, weight blocks, shared row tiles, reference explicit
input-copy elements, candidate explicit input-copy elements, their
difference, reference primitive calls and candidate primitive calls.
The reference counts use its actual tail block sizes. Route 1 takes
height, width, input/output channels, block and stride. Its eight
values are original valid-input MACs (excluding bias), padded GEMM
MACs (including bias), difference, total packed input elements,
valid input elements copied into patches, output blocks, patch row
tiles and GEMM calls. This exposes extra padded computation and
explicit data movement, not physical traffic, wall time or RSS.
No automatic dispatch. Candidate shape limits are enforced. A separate
independent enumerative oracle checks 13 ledgers and five refusals.

The benchmark accepts --kernel-timing. An optional NEX timing header
records elapsed seconds around the selected operator, including weight
range reads, conversion and output assembly but excluding checkpoint
index opening, input construction and result printing. Numerical stdout
is extracted unchanged before the exact hash check. Wall time and peak
RSS are still captured independently per child process. Alternating
pairs report both ratios; do not interpret either as network throughput.
Untimed probe selectors 0/1 preserve their original output protocol.
