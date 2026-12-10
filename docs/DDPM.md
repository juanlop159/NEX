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
