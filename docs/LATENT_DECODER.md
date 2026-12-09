# Latent decoder reference

`lib/latent_decoder.nex` provides an explicit shared image/video decoder contract. This is a small experimental architecture, not a port of any pretrained VAE.

- Input is a dense [time,height,width,channels] f64 tensor. Group normalisation is performed per frame across spatial positions and each channel group, with learned affine parameters. This avoids future-frame leakage through statistics.
- Causal 3D cross-correlation uses [out,time,height,width,in] weights, left temporal zero padding and symmetric spatial zero padding; the final temporal tap sees the current input frame. No future-frame samples are read.
- Stable SiLU and a learned per-pixel linear projection produce 3*s*s channels, followed by spatial subpixel rearrangement (pixel shuffle) to [T,H*s,W*s,3]. This preserves frame count, does not synthesize intermediate frames, and permits a single-frame image.
- The real-valued output is converted to RGB8 separately by clamping [-1,1] and rounding. The network itself returns unclipped activations for numerical comparison.

The binary test checkpoint contains artificial F16 weights, loaded through the NEX Safetensors reader. The independent standard-library Python implementation gathers causal inputs by source position rather than iterating kernel taps. It predicts all 96 output activations, checks three malformed calls and exercises hosted and native execution. The NEX fixture also checks a temporal impulse, subpixel layout and exact invariance of earlier output when future latents change.

No quality claim follows from these artificial weights. Production work requires a model-specific decoder adapter, trained weights, tiled inference with halo and normalization handling, temporal upsampling where required, GPU kernels and comparison against the source model's actual outputs. Scalar array and work caps remain in force.
