# NEX IMAGE / VIDEO: bounded causal decoding

This is a streaming execution contract for the existing experimental
latent decoder, not a new trained model. It emits an RGB frame as soon
as that frame's latent arrives, with the same frame-local normalisation,
causal convolution, SiLU, pointwise projection and spatial shuffle as
nl_decode. No future frame is accessed.

`ns_open(params,cfg)` owns a private copy of the ten configuration
values [h,w,ci,hidden,groups,kt,kh,kw,scale,eps]. Parameters are immutable
by caller contract. `ns_frame(state,latent)` produces one RGB tensor
and commits its normalised input to a circular history only after output
validation. `ns_reset(state)` logically resets the causal history.
The state is trusted, serially used, not a portable untrusted checkpoint.

History requires max(1,(kt-1)*h*w*ci) numeric elements, independent
of the number of emitted frames; the ring is never copied per frame.
Per-frame input/output, parameters and temporaries are additional.
For example 64x64x4 with kt=3 retains 32,768 FP64 elements (256 KiB
logical payload); 300 input frames would occupy 37.5 MiB as FP64
if all were held at once. This is storage arithmetic, not measured RSS.
The decoder has bounded resident history, not a complete streaming
video generator: denoising, motion planning, output encoding, and
training are distinct problems. The original tensor and work caps
remain; the stream may commit at most 1,048,576 frames before reset.

The test uses synthetic weights, non-square spatial dimensions,
two group-normalisation groups, temporal widths one and three,
seven frames (multiple ring wraps), exact batch equivalence inside
each runtime, reset parity and 1,008 independent Python reference
values. Six invalid requests are refused. No quality or performance
claim until corresponding measurements.
