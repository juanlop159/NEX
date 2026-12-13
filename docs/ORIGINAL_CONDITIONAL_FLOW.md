# Original conditional flow — experimental

This is a small, locally trained conditional velocity model, separate from
SD1.5, CLIP and TAESD. It uses no downloaded model files, reference image,
external dataset, ML package or generation API. Its synthetic training
targets are moving colored spots calculated by NEX. The learned family
is narrow and the network is pixel-wise: no spatial attention, temporal
attention, language encoder, latent codec or realistic visual synthesis.

## Model and learning

The network has 15 scalar features, 8 softsign hidden units and 3
outputs (147 trainable parameters). Features include normalized spatial
coordinates, scene time, horizontal displacement control, palette control,
coordinate products, integration time and the current RGB state. A fixed
negative-state skip is included in the velocity. Seeded uniform noise
u and analytic target y produce z=(1-t)u+t*y; supervised flow matching
minimizes mean squared error of predicted velocity against y-u.
The SGD schedule is 0.10/(1+i/updates). The training scene conditions
time, shift and palette are sampled at -1, 0, 1. Evaluation uses
previously withheld conditions time ±0.5, shift 0.35, palette -0.45
and a separate noise seed. This is synthetic interpolation, not proof
of generalization to novel semantic content.

Inference uses fixed-step midpoint integration from uniform RGB noise.
Noise is address-stable for a fixed resolution and seed across frame
times, not a learned temporal consistency model. The output is clipped
and rounded to RGB8 only at rendering.

## Agent interface

Copy examples/creator/flow-scene.json into a fresh trusted directory as
flow-scene.json. With a compatible NEX executable:

    nex run /path/to/NEX/tools/creator_flow_train.nex -1
    nex run /path/to/NEX/tools/creator_flow_train.nex 0
    nex run /path/to/NEX/tools/creator_flow_render.nex -1
    nex run /path/to/NEX/tools/creator_flow_render.nex 0

Training writes flow-weights.json, a local JSON checkpoint. Rendering
loads that checkpoint and does not retrain. Mode -1 validates without
writing; mode 0 renders all frames; positive N previews frame N-1.
Training seed and update count must match the stored checkpoint metadata.
Change noise_seed, time_start_q1000, time_end_q1000, shift_q1000 and
palette_q1000 to control new output; side, integration_steps, frames and
fps are separately bounded. The q1000 controls lie in [-1000,1000].
Use side 8..32, frames 1..12, integration steps 2..16, fps dividing
48000, updates 1..8192. The logical sample budget is 24576.
Only trusted locally produced checkpoints should be loaded. Shape and
magnitude checks are not authentication, proof of origin or protection
against every malformed input. Existing outputs may be overwritten.

creator_flow_scene.nex offers a combined train-and-render route.
creator_conditional_flow.nex is a fixed-condition numerical probe.
For video, the previous creator_original_silence.nex and NEX movie
command can assemble the frame sequence with explicit PCM silence.

## Evidence

Frozen NEX 0.0.18 Linux AMD64 binary, artifact 16617547341,
archive checksum verified, executable SHA-256:
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.
All eleven new NEX source files and independent scalar oracle were
checked against matching Git blobs after local execution.

Seed 17, 300 updates, 8x8, 2 midpoint steps: withheld-condition
MSE 0.03477259649220817 -> 0.01925362110161125.
Both run and interpret emitted identical 147 weights, metrics and three
PNG files. At 6000 updates, 16x16, 8 midpoint steps, the run route
reduced MSE from 0.034759352684855506 to 0.009432586208715376.
The large interpret invocation exceeded the command deadline.
The independent scalar oracle reproduced all 2880 RGB channel
values across the small and large run fixtures exactly, and both
evaluation MSEs within floating-point rounding. All 147 gradient
components matched independent central finite differences with
maximum absolute error 1.4741163151255066e-11; gradient text matched
between routes. The oracle checks sampling and derivatives, not a
separate full training implementation.

The small checkpoint was byte-identical across train routes:
504690f0bb69d2ebdd5c81a8c2989351349a8a0dbff4e229b88753379d66972a.
All three run-route loaded frames matched combined training/rendering;
the interpret loaded preview also matched. Changed palette and shift
changed output; invalid fps and truncated checkpoint refused before
PNG writes. The complete registered test driver passed the run
route; the combined interpreter run exceeded the local 40-second
deadline. Remaining full test and clean Linux/macOS/native gates
are pending. The local test used the parent PNG decoder's equivalent
read implementation, not a full clean repository checkout.

The 16x16 three-frame sequence was muxed by NEX movie at 24 fps,
with NEX-generated 48 kHz stereo silent PCM (6000 samples/channel).
Independent ffprobe verified stream metadata. AVI SHA-256:
2fdc325d238a1ab7d4f7ed7313b44de5e9452300d0cdb38ed5e8c8ec966ef5ba.
PNG SHA-256:
1cb60f9a76baf638f14900d269b34d9a2648953e7f3f6957069f37bd1780d2d6
6699be385cf72a34dd2df3a1ef79ec75c667e96b83c38a06a3b8116dd10b4fb5
01138deb8917e39533c6f18309c8960f5ef9b65ec781246b943bdf4227880542.

No production image/video quality, temporal realism or model superiority
claim. This is a small original learned component, hosted on the
existing runtime. No changes to Codex Vision or default dispatch.
