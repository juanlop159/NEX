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
