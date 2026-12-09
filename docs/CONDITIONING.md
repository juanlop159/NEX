# Spatial, temporal and conditional model primitives

This layer defines reusable scalar reference math, not an existing pretrained model architecture. It leaves earlier transformer blocks unchanged.

- `nc_time(t,d,theta)`: adjacent sin/cos pairs, t in [0,1], even d, geometric frequency spacing. A future learned conditioner may project this embedding into adaptive-normalisation and gating vectors.
- `nc_grid`: time/y/x patch-grid coordinates ordered identically to the cuboid patchification contract. `nc_rope3` rotates disjoint even feature bands within each head, one band per axis. The band-specific frequency schedule restarts on each axis.
- `nc_adaln`: population layer normalisation followed by per-feature (1+scale) and shift. `nc_residual`: per-feature gated residual. A zero gate is an exact identity on supported finite inputs.
- `nc_cross`: rectangular latent-to-context multihead cross-attention with independent context width. `nc_condition`: adaptive normalisation, cross-attention and gated residual. The modulation vector is supplied externally; there is no tokenizer, trained time network, or text encoder here.

This adds a reusable conditioned branch for both image and video latent token sequences. It is not a complete DiT, does not implement joint attention or model-specific masks, and does not guarantee temporal consistency. An image can use a single temporal grid position. A future model adapter must match its own coordinate, timestep, rotary, normalisation and weight layout conventions exactly.

The test covers patch-grid layout, axis-isolated rotations, sinusoidal pair norms, zero-gate identity, and changes in context. An independent standard-library Python oracle computes adaptive normalisation, projections, shifted attention and residual output from fixed artificial weights on both execution paths. CI must pass before integration. No performance or quality claims.
