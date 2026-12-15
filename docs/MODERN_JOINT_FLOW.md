# Modern joint-flow core (reference research)

Target shape source: official FLUX.2-klein-4B transformer configuration
https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/main/transformer/config.json
and model architecture reference
https://github.com/black-forest-labs/flux2/blob/main/src/flux2/model.py .
The published configuration declares 24 heads of width 128, four
rotary axes of width 32, 5 double-stream and 20 single-stream blocks,
hidden 3072, MLP ratio 3 and input 128. Model card states Apache-2.0;
check actual asset licensing and pin hashes before use. No model
weights downloaded, bundled, or executed by this branch.

This is an independent bounded reference of shared mathematical
components, **not a FLUX.2 checkpoint-compatible renderer**. In
particular, our explicit time/row/column/sequence IDs are a NEX
convention, not a verified match for the publisher's position IDs.
No reference-image token mask, Qwen text encoder, full image codec,
model-specific scheduler, or weight shard mapping is implemented here.

## Implemented

- Reversible HWC spatiotemporal patch packing; token order t/y/x,
  inner patch order channel/t/y/x, explicit four-axis IDs.
- Multi-axis rotary phase cache, one vector per token, shared over
  heads; inverse rotation, independent configurable axis widths.
- Per-head Q/K RMSNorm and full joint attention of text and image.
- Time embedding, shift/scale/gate affine-free LayerNorm, SwiGLU.
- Two-stream blocks with independent projections, normalization and
  gated residual updates; single-stream fused QKV/MLP blocks and
  visual-only output readout; configurable bounded stack.
- Windowed OI checkpoint projection: validate exact full tensor
  shape, read selected output rows in bounded panels, no full
  materialization, optional BF16 Vision host or scalar NEX path.
  Only the selected rows' values are checked; validate external
  assets by immutable hashes before inference.

The reference dense weights/activations use existing 1M-element
array and 50M-work limits. Full-size weights cannot be passed to
the synthetic stack. Range-window projection is a separate building
block, not yet wired into the full model graph. Model geometry can
be planned without weights:

    python3 -B tools/modern_flow_plan.py /path/to/transformer/config.json --visual-tokens 1024 --text-tokens 256

For that illustrative sequence: a fused single-stream input projection
has 27,648 output columns, 84,934,656 parameters, 169,869,312 BF16 bytes;
at most 341 output rows per 1M-element weight panel, at least 82 panels.
The reference activation cap does not fit this full fused result.
Those are shape calculations, not RAM/latency measurements. The
planner deliberately reports the remaining blockers.

## Audits

    python3 -B tests/modern_flow_plan_check.py
    python3 -B tests/modern_flow_check.py /absolute/nex
    python3 -B tests/modern_flow_range_check.py /absolute/nex
    python3 -B tests/modern_flow_range_check.py /absolute/nex-vision-portable-linux-amd64 --vision

The joint-flow test compares two double and two single blocks
against an independent scalar reference, checks zero gates,
text sensitivity, exact spatiotemporal pack/unpack, four-axis rotary
on 24 heads x 128 dimensions, time embedding and refusals.
The range test uses a real small BF16 safetensors file, nonzero
row offsets, uneven panels and nonfinite selected versus
unselected rows. No real model weights or visual results in these
fixtures. Run/interpret required.

Local isolated NumPy vs PyTorch float64 arithmetic:
two double plus two single blocks on 7 tokens (2 heads, width 8)
maximum absolute difference 1.8041124150158794e-16; four-axis
rotation/inverse at 24 heads x 128 dimensions maximum complex
error 8.95090418262362e-16. These are independent mathematical
checks, NOT execution of the NEX source. Full checkout inaccessible
in developer container (DNS); exact NEX tests, host, physical M4
and CI pending. No main, default, goldens, tolerances or releases changed.
