# Conditioned convolution-attention flow — experimental

This reference network joins the original synthetic flow matching lane with
the spatiotemporal convolution and attention operators. Training, derivatives,
noise sampling, integration, checkpointing and PNG output are NEX code.
It uses no externally trained parameters, data or generation API. The
existing hosted NEX runtime is still required. This is not a text-to-video
model or an evaluation against commercial creative systems.

## Architecture and objective

The input is a channels-last T,H,W volume of four features per sample:
current scalar state, integration time, and two relative scene coordinates.
The scene coordinates are functions of normalized location, horizontal shift
and speed controls. The first cross convolution has 4 inputs and 2 outputs
(58 parameters including bias). Softsign activation precedes mean pooling
into one two-component token per frame. Four learned 2-to-2 affine
projections (24 parameters) implement Q, K, V and output projection, with
full bidirectional frame attention. The resulting frame context is
broadcast as a residual over spatial features. The final cross convolution
has 2 inputs and 1 output (15 parameters); its output subtracts the current
scalar state. Total 97 trainable parameters. This is frame-token attention,
not global pixel-token attention.

For uniform seeded noise u and analytic moving-spot target y, train the
velocity on z(t)=(1-t)u+t*y with target y-u. Training uses complete 3x3x3
volumes. SGD has a decreasing rate; the opt-in Adam path uses constant
caller-selected rate, beta1=.9, beta2=.999, epsilon=1e-8 and global L2
gradient clipping. Analytic reverse accumulation includes every projection,
pooling/broadcast, convolution and fixed state skip. nca_backward exposes
the vector-Jacobian product for both parameters and input features.
The original field is a narrow scalar synthetic family, not a learned RGB
or language-conditioned world model.

Joint inference integrates the entire volume from seeded noise with fixed
midpoint steps. Palette conversion is explicit postprocessing from one
scalar to three display bytes, not learned color. Frame count 1..8,
height/width 2..16, T*H*W<=1024, steps 2..16, volume*steps<=2048,
fps 1..60 dividing 48000; shift and speed q1000 in [-1000,1000].
These are logical budgets and not runtime latency guarantees.

## Guided generation

The optional guided sampler constrains protected samples to the straight
noise-to-known trajectory at each integration point and midpoint. The
known scalar is the weighted display RGB luminance of a trusted aligned
reference. White binary mask pixels are generated, black pixels protected.
All-known returns known scalars without model inference; all-selected
delegates to the unmodified sampler. Final protected RGB bytes are copied
exactly from the reference, not reconstructed from the scalar. Context is
available to the network, but it has not been trained on inpainting,
occlusion or real-world photographs. It does not guarantee a plausible
repair, continuity, lighting match or semantic edit.

## Resumable training

The inference checkpoint contains architecture schema, initial seed, update
count and six parameter arrays of sizes 58,15,6,6,6,6.
The Adam state separately stores first/second moments, initial seed,
random-stream state, cumulative update count and rate/clip controls.
Initial seed and optimizer controls must match on resume. Update budget
is cumulative, maximum 256. The export tool drops optimizer state.
Checkpoints are trusted local files only; validation does not authenticate
origin, make writes atomic or protect against every malformed input.
Use separate work directories and backups. See CONDITIONED_ATTENTION_WORKFLOW.md
for commands and CONDITIONED_ATTENTION_EVIDENCE.md for conformance.
