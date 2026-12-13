# Original spatiotemporal learning — experimental

The NEX-owned training lane now has shared spatial/temporal convolution,
a residual sequence denoiser, local checkpoint persistence, RGB sequence
refinement and explicitly masked output. No external training data,
weights, ML package or remote generation API are used by this prototype.
The existing hosted NEX executable remains a runtime dependency.

## Operators

st_grid.nex builds a zero-padded T,H,W grid. T=1..8, H,W=2..16,
T*H*W<=1024. The seven taps are center, X-, X+, Y-, Y+, T-, T+.
The channels-last convolution has 1..4 input and output channels.
Each output channel stores its bias followed by 7*Cin weights.
st_conv_backward.nex returns gradients with respect to inputs and
shared weights. Missing neighbors contribute exactly zero.

The experimental residual network has a 1->2 cross convolution,
softsign activation, a 2->1 cross convolution and input addition.
There are 31 trainable parameters. Training uses complete 3x4x4
grayscale sequences, analytically computed moving spots, uniform
additive noise, seeded initialization and SGD. The training conditions
are discrete; evaluation uses shift 0.35 and speed -0.45, seed 71.
These are synthetic held conditions, not independent real-world data.
The same grayscale weights are applied to each RGB channel separately.
The model is a denoiser with supplied input, not a text-to-video generator.

## Agent workflow

Use a fresh directory. With a compatible NEX executable:

    nex run /path/to/NEX/tools/creator_st_train.nex -1 17 256
    nex run /path/to/NEX/tools/creator_st_train.nex 0 17 256
    nex run /path/to/NEX/tools/creator_st_demo.nex 8
    nex run /path/to/NEX/tools/creator_st_refine.nex -1 3 8 8 1000
    nex run /path/to/NEX/tools/creator_st_refine.nex 0 3 8 8 1000
    nex run /path/to/NEX/tools/creator_st_metrics.nex 3 8 8

Train accepts seed and 1..256 updates. Mode -1 validates without writing;
mode 0 writes st-weights.json. Only trusted locally produced weights
should be loaded; dimensional/magnitude checks are not authentication.
The demo writes noisy_NNN.png and target_NNN.png. The refiner consumes
noisy_NNN.png in order, checks the shared shape, and writes frame_NNN.png.
Its last argument is blend in q1000; zero preserves input pixel bytes
exactly. Input dimensions must be aligned; no automatic resizing.

For selective refinement, provide matching repair_NNN.png masks
(binary replicated RGB: white selected, black preserved) and run
creator_st_masked.nex MODE T H W BLEND. All input and mask files are
read before output. The network may use surrounding retained pixels
as context, but black-mask output pixels are exact copies of input.
This is not an inpainting model trained on disocclusions. It cannot
synthesize reliable missing geometry. It can accept candidate frames
and masks from the procedural/film lanes, but an end-to-end learned
scene integration is not yet validated.

Metrics compare to an explicit target sequence in normalized display
RGB, and report MSE and MSE of differences between consecutive frames.
Temporal difference error alone is not a perceptual motion metric.

## Attention operators

st_attention.nex provides bounded scaled dot-product attention,
stable rowwise softmax, and explicit binary allowed-key masks.
Query and key counts 1..32; key and value widths 1..8.
Each query must have at least one allowed key. Forbidden weights are
exactly zero. st_attention_backward.nex differentiates Q/K/V;
st_attention_mask.nex builds local bidirectional or causal frame-token
windows. These are standalone verified reference operators: attention
is not yet trained as part of the residual denoiser. No GPU acceleration
or production tensor throughput is claimed.

See SPATIOTEMPORAL_EVIDENCE.md for isolated results and validation handoff.
