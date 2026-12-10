# Discrete DDPM and CIFAR10 integration target

The next pretrained image target is google/ddpm-cifar10-32, an unconditional
pixel-space diffusion model (Apache-2.0), not a text-conditioned latent model.
The published Safetensors variant was added in revision
267b167dc01f0e4e61923ea244e8b988f84deb80; published SHA-256
1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f.
See https://huggingface.co/google/ddpm-cifar10-32
and the original scheduler_config.json. Its documented linear beta schedule
runs from 0.0001 to 0.02 over 1000 training timesteps, fixed-large variance.
No model weights are distributed with NEX.

lib/ddpm.nex implements cumulative binary64 alpha products, leading
timestep spacing, explicit epsilon prediction, optional clean clipping
to [-1,1], fixed-small (posterior) and fixed-large (effective beta)
variance, and reverse transitions between arbitrary descending training
indices. previous=-1 returns the predicted clean sample exactly, with
no additional noise. The caller supplies the full noise tensor for each
step; there is no hidden randomness or claim of seed parity with PyTorch.
The public functions validate shapes, finite values and monotonically
decreasing positive alpha products. The independent Decimal oracle
computes the Gaussian conditional mean using precision addition, rather
than copying the NEX posterior coefficients. It checks 248 values over
16 configurations, including skipped steps, both variances, clipping,
terminal handling and nine invalid requests on the three execution paths.

The scheduler uses binary64, not the float32 beta rounding of a specific
Diffusers release. It is a tested-reference candidate, not yet proof of
checkpoint compatibility. The pinned file and actual graph still require
real-weight verification. This module cannot produce a learned image
without an epsilon predictor; it does not use BERT or TAESD.

## Partial original U-Net graph

lib/unet_ops.nex implements spatial GroupNorm, the documented sinusoidal
time embedding with frequency shift one, range-backed original dense
orientation, F32 convolution with output-channel chunking, and a same-width
residual block with additive time conditioning. nu_cifar_stem connects the
original time MLP, input convolution and first down-block residual; it
returns the three intermediate arrays. It is not a complete U-Net. Spatial
normalisation uses all pixels of the supplied tensor, not independent
per-tile statistics. Convolution tiles preserve the original inner sum
order. Weight chunks are bounded to 64 output channels and the existing
array/work caps; total layer work is limited to 600 million products.

The hermetic groupnorm/time fixture compares 456 values against an
independent reference and refuses four invalid requests. The optional
real-weight workflow downloads the 143 MB checkpoint only with explicit
--download, verifies its published SHA-256 and checks the pinned config
and scheduler fields before inference. It compares 16,896 values across
time, input convolution and first residual on a deterministic 8x8 input
at timestep 317 against PyTorch FP64 on both hosted paths. The actual
checkpoint key layout and pinned config must pass this gate. The file was
not downloaded or executed in the authoring environment. No generated
image, full-size U-Net result or inference speedup is claimed.

Remaining graph: downsample, upsample, skip concatenation, channel-changing
residuals, spatial attention, mid/up blocks and final prediction. BERT and
TAESD are not part of this unconditional pixel-space model.

## Spatial and channel-changing operators

lib/unet_spatial.nex adds bottom/right-zero-padded stride-two downsampling,
nearest-neighbour doubling, HWC skip concatenation, bounded 1x1 shortcut
projection, channel-changing residual blocks and spatial self-attention.
The reference config has attention_head_dim=null, interpreted as one head
by Diffusers UNet2DModel v0.30.3. Old query/key/value/proj_attn and modern
to_q/to_k/to_v/to_out.0 name families are supported, with exact shapes
required; the real checkpoint schema is still checked by the next graph
gate. The spatial fixture checks 114 dyadic values against a rational
reference, including asymmetric border padding and channel order, plus
three invalid requests. Existing stem and scheduler tests remain intact.

## Complete original U-Net topology (experimental)

lib/cifar_unet.nex assembles four down blocks (two residuals per block),
12 LIFO skip tensors, middle residual-attention-residual, four up blocks
(three residuals each), spatial attention at the second down/third up
block, and final group norm, SiLU and RGB epsilon projection. The public
predictor accepts square 8, 16 or 32 input with three channels; 32 is the
trained resolution. It returns the complete epsilon and 12 block trace
triples (element count, first value, last value). It reuses the validated
checkpoint index, not a fully resident model. Each kernel retains its
existing shape and work caps; skip activations are intentionally resident.
The full gate retains the earlier stem check, installs Diffusers 0.30.3
only as an independent test oracle, loads original weights strictly with
its own legacy attention conversion, and uses classic attention. The
only numerical reference override is FP64 evaluation of the weight-free
timestep sinusoid, because upstream creates that projection in FP32.
The gate compares every epsilon value and 36 trace values for 8x8 (run
and interpret) and original 32x32 (run), with unchanged tolerance
abs=1e-9, rel=1e-8. No native full-weight graph run is claimed by this
gate. The complete adapter and reference are new and not yet executed.

## Four-step trajectory and precise reference contract

The full 32x32 upsample convolution has 32*32*256*256*9 = 603,979,776
nominal products. The outer U-Net layer cap is explicitly raised from
600 to 640 million for this model; the per-kernel 50-million cap, resident
array cap, spatial halo limits and accumulation order remain unchanged.
The Diffusers reference uses classic attention with upcast_softmax disabled
because legacy blocks otherwise downcast FP64 scores to FP32. The only
reference adaptations are the FP64 sinusoid and FP64 softmax; no weights,
model topology or numerical tolerances change.

lib/cifar_sample.nex connects the complete predictor to nd_step with a
shared explicit F32 Gaussian noise fixture (initial plus four noise arrays)
and four leading-spaced timesteps [750,500,250,0]. It reuses the checkpoint
index for all steps. The independent oracle uses upstream Diffusers FP64
and a Decimal schedule with the Gaussian posterior precision formula.
It compares all 12,288 intermediate sample values and 3,072 final RGB
channels, requiring exact PNG pixels. CI retains the resulting PNG only
if these checks succeed. Four steps are deliberately a correctness smoke
test, not a quality baseline or a claim of competitive text-to-image
performance. The trained model is unconditional; no prompt is accepted.
All new full-graph and sample checks are pending actual execution.

The 4ddc1ad7 full-graph workflow failed on both platforms before NEX
execution: UNet2DModel v0.30.3 has no set_attn_processor method. The
reference now sets AttnProcessor on the individual Attention modules,
asserting exactly six modules and retaining FP64 softmax. The original
strict checkpoint load succeeded before that API error. No expected
values or tolerances were modified to address it.

A separate static arithmetic check of the complete 32x32 graph found
52 spatial 3x3 convolutions (including the stride-one work used for
downsampling), 5,755,650,048 nominal products, maximum layer work
603,979,776, and 618,496 numeric values across the 12 skip tensors
(4.71875 MiB FP64 payload, not process RSS). All checked layer, kernel,
halo and array caps were satisfied and every skip was consumed at the
matching spatial resolution. This is a shape/work check, not inference.

## Direct stride-two downsample kernel

The former nu_down2 padded the complete HWC input, computed an entire
stride-one convolution and retained only the odd-indexed centers. The new
optional tensor_down2 builtin computes only retained positions, with an
implicit zero row/column at bottom/right. For even h,w the result has
(h/2)*(w/2)*co elements, compared to (h+1)*(w+1)*co temporary elements in
the former dense path. The conservative number of convolution positions
is reduced by 1- (h*w/4)/((h+1)*(w+1)); this is an operation-count bound,
not a measured wall-time or RSS improvement. Each retained sum keeps the
same ky,kx,channel order and skips exactly the same invalid taps. The
native kernel uses ordered f_dot2 with scalar tails and reacquires its
array roots after allocation. Existing tensor_conv3 is unchanged. The
host compatibility code mirrors its ordered arithmetic. nu_down2 loads
only bounded output-channel weight chunks and maintains the 50-million
product cap per primitive; the previous implementation is preserved as
nu_down2_reference and fallback. The new differential fixture compares
648 exact outputs over 81 shapes against independent rational arithmetic
and the padded scalar implementation, with five invalid cases. Existing
range-backed spatial fixture also checks exact old/new equality. No
performance claim until full real-weight CI is measured.

## Real generation milestone and paired downsample gate

The original full-graph implementation at 403d724aa82ecec5b79a5f2fa2557d342700e782
passed the Linux real-weight gate (job 149248191205). The 32x32 epsilon
prediction had max absolute error 5.551115123125783e-15; the four-step
trajectory matched 12,288 values with max error 3.752553823233029e-14 and
all 3,072 final RGB channels exactly. NEX hosted run took 120.948730901 s
and 50,601,984 bytes RSS; the independent Diffusers FP64 reference took
3.095944674 s and 801,787,904 bytes RSS. The PNG is archived in artifact
16418882380. This result predates the new stride-two optimization. It is
not a visual-quality score, native VM benchmark or Apple Silicon result.

https://github.com/juanlop159/NEX/actions/runs/48573656711/job/149248191205

The new paired benchmark holds the first learned downsample's original
weights, the deterministic 32x32x128 input, process executable and
output fixed. It compares all 32,768 activations to a PyTorch FP64
stride-two convolution with explicit asymmetric padding; both NEX paths
must also be exactly equal to each other. Three alternating pairs follow
one warm-up per path. The report records wall time, RSS and hashes without
a speed threshold. The native tensor GC fixture additionally requires an
actual relocation during tensor_down2's result allocation, and checks the
retained inputs and exact result. No new speedup is asserted before CI.

## Native ARM64 real-weight gate

The pretrained U-Net workflow now also builds the native seed fixed point
and VM, self-compiles the full model program to NEXBC1 with the native
compiler, and executes both native run (source compilation included) and
exec (self-built bytecode) against the same original checkpoint and
independent Diffusers FP64 oracle. All 192 epsilon activations and 36
block-trace values for the 8x8 fixture must satisfy the original
abs_tol=1e-9/rel_tol=1e-8 contract. Both native modes must match exactly,
including block dimensions. The report includes seed, VM, core, bytecode
and checkpoint hashes, bootstrap and self-compilation separately from
inference time, per-process RSS and explicit QEMU labelling. Go is used
for the initial bootstrap only, not either native inference command.
The native gate defaults to 8x8 to bound emulation cost; 32x32 can be
requested manually on physical Apple Silicon. No native result is claimed
until the workflow completes.

    sh build.sh
    python3 tests/cifar_native_check.py --weights /tmp/ddpm-cifar10.safetensors \
      --size 8 --report /tmp/cifar-native.json

The earlier hosted 32x32 trajectory remains mandatory and unchanged.

## Direct spatial convolution blocks

The U-Net channel chunks formerly used halo tiling for calls exceeding the
50-million product cap. tensor_crows(x,w,b,h,wid,ci,co,first,count) now
returns only a contiguous interval of flattened spatial positions, using
the full original HWC source. No halo crop or discarded border output is
allocated. All retained accumulations preserve ky/kx/channel order, with
ordered native f_dot2 and scalar tails. Dimensions, span, input types,
finite bounds, output size and the existing 50-million product cap are
checked before allocation; the higher-level ta_conv3_rows keeps the
200-million layer-chunk bound and old halo fallback. The original
stride-one and halo implementations remain unchanged. The fixture checks
2,700 rational outputs over 180 shapes, unequal blocks including row
crossings, eight refusals and a non-contraction cancellation witness.
No measured speedup is claimed until paired real-weight execution.

## Fused GroupNorm and SiLU

The optional tensor_gsilu(x,gain,bias,h,w,c,groups,eps) primitive keeps
one output array rather than a normalised tensor followed by a separate
SiLU tensor. Global per-group mean and population variance are evaluated
in exactly the former HWC order. The affine expression and stable SiLU
branch use the same individual FP64 roundings. This is operator fusion,
not fused multiply-add or a change in precision. Residual and final
output stages use nu_norm_silu, with the original operations as fallback.
Attention's GroupNorm remains unfused, because no SiLU follows it. The
fixture compares 576 independent outputs in 12 configurations including
constant groups, large input magnitude and saturated activation tails,
and exact equality with the unfused route plus seven invalid cases. The
GC fixture requires actual relocation inside both new kernels and checks
source preservation and known outputs. No measured speedup yet.

## Performance evidence and block profiling

The 403d724a real-weight workflow passed on both platforms, including
32x32 generation with exact RGB. Apple Silicon's hosted four-step process
was 143.937504958 s, RSS 57,638,912 bytes and max error 2.3092638912203256e-14.
At db660dd5 the Linux hosted generation passed in 117.721565630 s,
RSS 51,060,736 bytes. The same binary's paired first downsample achieved
median paired speedup 2.314749923 (1.19428 vs 0.51600 s medians), exact
32,768 values. The native ARM64 full U-Net on 8x8 also passed under QEMU,
run and self-built exec exactly equal, epsilon max error 3.9968028886505635e-15.
Those results predate the spatial-block and fused GroupNorm optimisations.
See https://github.com/juanlop159/NEX/actions/runs/48575949847/job/149256366173.

The new operator-pair harness independently verifies the first 64 output
channels of the original first residual convolution (65,536 values) and
full first GroupNorm+SiLU (131,072 values). Each compares same-binary
reference/direct variants to PyTorch FP64, requires exact old/new output
and reports both internal operator duration (excluding weights and print)
and fresh-process duration/RSS for three alternating pairs after warm-ups.
No minimum acceleration threshold is imposed. The profile route additionally
measures the 12 consecutive full-graph stages (time embedding, input,
four down blocks, mid, four up blocks, output). It checks all 36 trace
values and 3,072 epsilon values against the existing independent full
reference. Stage times include weight loading and block orchestration;
they are not isolated per-kernel timers. The original two-element predictor
return and unprofiled inference remain unchanged. All measurements are
archived with the source, checkpoint and binary hashes. No GPU performance
claim, and no visual quality claim. The real-weight workflow retains all
previous conformance gates.

## Full native learned trajectory on physical Apple Silicon

The macOS real-weight workflow now additionally bootstraps the ARM64 VM,
self-compiles the existing full DDPM sample program to NEXBC1 inside the
native VM, and runs all four 32x32 diffusion steps using native exec.
It uses the same pinned original weights and explicitly shared noise as
the established hosted gate, checks all 12,288 trajectory values at the
unchanged tolerance and all 3,072 final RGB channels exactly against the
independent Diffusers/Decimal oracle. It archives the actual native PNG,
its hash, decoded RGB hash, noise/weights/core/compiler/VM/bytecode hashes,
per-step error and RMSE, native process RSS/time, and separate bootstrap
and self-build measurements. It refuses an emulator or non-ARM64 Darwin
host; Linux retains the earlier 8x8 native gate under QEMU. Neither the
hosted generation gate nor the 8x8 run/exec parity gate is removed.
The native 32x32 trajectory is a new validation requirement, not a
completed result or a quality benchmark.

    sh build.sh
    python3 tests/cifar_native_sample_check.py --weights /tmp/ddpm-cifar10.safetensors \
      --report /tmp/cifar-native-sample.json
