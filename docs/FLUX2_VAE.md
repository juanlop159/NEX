# FLUX.2 VAE decoder and prepared-token image pipeline (research)

Owner direction: assistant-hosted/authorized execution is primary;
the device receiving a PNG is not the inference host. This branch
extends #134's context/latent bridge to an actual RGB/PNG interface.
It is not yet a trained-model image result or a quality claim.

## Publisher reference and source identity

The FLUX.2 autoencoder is distributed under Apache-2.0 (publisher
README). This adapter targets the Diffusers-format VAE from the
publisher's Klein 4B repository, not the original ae.safetensors
layout. Architecture verified against the published config and
original decoder source.

- Repository: black-forest-labs/FLUX.2-klein-4B.
- Source: vae/diffusion_pytorch_model.safetensors.
- Published SHA-256:
  ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04
- Published file size: 168,120,878 bytes.
- 32 latent channels; 2x2 patch packing -> 128 features per token.
- Four up stages (512,512,256,128), three residual blocks each,
  32 normalization groups, mid-block global attention.
- Expected decoder subset: 142 tensors; 49,620,515 elements including
  batch-normalization statistics. Computed from architecture, not from
  inspection of downloaded source bytes.

References:
https://github.com/black-forest-labs/flux2#flux2-autoencoder
https://github.com/black-forest-labs/flux2/blob/main/src/flux2/autoencoder.py
https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/raw/main/vae/config.json
https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/raw/main/vae/diffusion_pytorch_model.safetensors
https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/autoencoders/autoencoder_kl_flux2.py

## Trusted asset preparation

    python3 -B tools/flux2_vae_assets.py plan
    python3 -B tools/flux2_vae_assets.py extract SOURCE flux2-decoder.safetensors
    python3 -B tools/flux2_vae_assets.py verify SOURCE flux2-decoder.safetensors

No download or installation. The operator supplies the exact original
file and verifies its license. The temporary standard-library Python
preparer checks full source SHA/size, bounded contiguous safetensors
descriptors, exact selected shapes, finite encodings and stable file
identity. It ignores unused encoder tensors and permits only the
specific scalar I64 batch-normalization counter in the source.
Output is a new decoder-only safetensors file, no dtype conversion,
no numerical re-encoding, no overwrite; the selected bytes are
independently compared to the original before publishing. Retain the
receipt and verify both immutable assets. Source tensor names/ranks
are still expected profile names until a real source audit passes.

## NEX implementation

All decoder math is implemented in NEX. Packed latents are denormalized
per feature using running mean and sqrt(variance+1e-4), then rearranged
from [channel, patch-row, patch-col] into HWC. The post-quant projection,
conv-in, mid residual/attention/residual, four up stages and output
normalization/convolution implement the defined reference.

Spatial tiles retain global coordinates. Every convolution gathers
the true global neighbors (zero padding only at the image border).
Weight panels are range-read OIHW and transposed into patch-by-output
matrices. No full im2col image or full decoded weight tensor is
required. The optional host accelerates bounded matrix multiplications.

GroupNorm uses two global passes for population mean and variance,
not independent normalization for each image crop. Bottleneck attention
uses online max/denominator/weighted-value updates across all key tiles.
No flattened full K/V array or dense global attention score matrix.
Nearest-neighbor upsampling uses global coordinates. No seam blending
or approximate local attention is substituted for full-image semantics.
Floating point grouping may differ at rounding level; this is FP64
reference arithmetic, not BF16 publisher activation parity.

Each array has a one-million-element cap; outer pixel tiles are bounded
separately. The current diagnostic preflight accepts at most 32x32 packed
tokens in each spatial axis (up to 512x512 RGB), subject to all work,
tile, array and transport limits. This is a research cap, NOT a hardware
or product quality ceiling. At 512x512 and tile 64, a full 256-channel
feature map has 67,108,864 values (512 MiB FP64 logical payload).
Several live feature maps and scratch can coexist; this is not peak RSS.
No large-resolution inference or throughput has been measured.

## Diagnostics

Use a fresh private working directory with the verified decoder.
flux2-decode.json has schema nex-flux2-decode/1, geometry
[32,32,512,512,256,128,3], patch_height, patch_width, latents (ragged
packed-token arrays), opts [input_token_tile,spatial_pixel_tile,panel].

    nex run /absolute/NEX/tools/creator_flux2_decode.nex 1 0

Mode 1 enforces publisher geometry. Mode 0 allows small test fixtures.
Both diagnostics accept a second argument selecting the backend.
Use 0 for the scalar reference, 1 for the optional Vision host or 2
for the standard CPU runtime. Backend 2 requires the five-argument
`tensor_gemm` primitive and checks it before opening any asset.
The program writes flux2.png and prints pre-clamp
RGB floats for diagnostics. Image bytes are floor((clamp(x,-1,1)+1)*127.5).
The trusted diagnostic does not implement a worker's immutable file
publication, job resume, or remote delivery contract.

The combined diagnostic takes qwen-klein-image.json, schema
nex-qwen-klein-image/1, with qwen and klein fields as the previous
prepared-token step job (omit step; provide initial packed latents
and steps), and vae {geometry,patch_height,patch_width,opts}, with
opts [spatial_pixel_tile,panel]. Qwen context is evaluated once and
kept in tiles for all flow steps, then passed directly to the VAE
without context/latent-wide decimal serialization between models.

    nex run /absolute/NEX/tools/creator_qwen_klein_image.nex 1 0

To select CPU GEMM with verified assets in publisher mode, run the
appropriate command in the corresponding private input directory.

    nex run /absolute/NEX/tools/creator_flux2_decode.nex 1 2
    nex run /absolute/NEX/tools/creator_qwen_klein_image.nex 1 2

Each command writes the same output filename. Use separate directories
to retain each result. [Window reuse and CPU evidence](FLUX2_WINDOW_REUSE.md)
describes the small synthetic tests and their limits.

Original mode uses BF16 Qwen reference shards, original Klein BF16 and
the verified VAE subset; requires 512 prepared token IDs and four flow
steps. Tokenizer/template, FP8 publisher Qwen path, latent RNG/packing
and IDs must still be compared to official inputs. No automatic
weights, proprietary inference calls, or provider integration claimed.

## Evidence gates

    python3 -B tests/flux2_vae_check.py
    python3 -B tests/qwen_klein_vae_check.py
    python3 -B tests/flux2_vae_check.py /absolute/nex
    python3 -B tests/qwen_klein_vae_check.py /absolute/nex
    python3 -B tests/flux2_vae_check.py /absolute/nex --cpu-gemm
    python3 -B tests/qwen_klein_vae_check.py /absolute/nex --cpu-gemm
    python3 -B tests/qwen_klein_vae_check.py /absolute/nex --cpu-gemm --wide --route run
    python3 -B tests/flux2_vae_check.py /absolute/nex-vision --vision
    python3 -B tests/qwen_klein_vae_check.py /absolute/nex-vision --vision

Fixtures use synthetic BF16, independent dense FP64 equations,
asymmetric tile partitions, full spatial normalization, global
attention, exact source/subset bytes and actual PNG raster checks.
Combined test spans prepared IDs, context, two flow steps, decoder
and PNG, including changed IDs, retiling and shape refusals. No
historical tolerances/goldens changed; new fixture tolerance 1e-9.

Author executed isolated NumPy decompositions on Linux:
- 37-token 12-channel global attention, large logits, four key/query
  partitions: maximum difference 4.440892098500626e-16.
- 5x7x12 global group norm, four partitions: 8.881784197001252e-16.
- 5x7x4 -> 6-channel 3x3 convolution, four partitions: 5.329070518200751e-15.
These early checks cover the tiled equations. Later [NEX runtime
tests](FLUX2_WINDOW_REUSE.md) used the verified Linux host and
synthetic BF16 fixtures. Publisher-weight validation remains open.

Next: independent exact SHA fixture audit, real source SHA and subset
descriptor audit, official VAE parity on identical prepared latents,
then prepared token/latent real pipeline, tokenizer and RNG parity,
quality assessment, and scalable GPU executor work. A PNG made from
tiny random fixture weights is not a generated recognizable scene.
