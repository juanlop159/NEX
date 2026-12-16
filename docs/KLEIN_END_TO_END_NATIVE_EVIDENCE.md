# Executed Linux end-to-end synthetic neural image evidence

This is an actual execution of NEX code, not a procedural replacement
or an original pretrained model quality demonstration. The author used
the previously audited NEX 0.0.18 Linux binary recovered from artifact
16726717902, run 49064867632:
SHA-256 63c9bb650cb809fa8c646cfb023d44993959f96bfb0a50319e7a2f82cba2b854.
The relevant source files were reconstructed and their Git blob hashes
checked against the candidate at bea91c3d60ef7bff6af2083d19ad96b5b34fd4f9.

## Executed component and complete image checks

- Static conditioning diagnostic: native run with 1, 2 and 4 Euler
  intervals, 84 latent component comparisons, maximum absolute error
  3.3306690738754696e-16. Exact baseline/cached velocities, cached
  context and phase immutability, and initial step replay checked.
- Native interpret: one representative one-step trajectory, 12
  components, maximum absolute error 1.1102230246251565e-16.
- Complete seeded native run: Qwen synthetic BF16 encoder, two Euler
  intervals through a structurally complete tiny Klein transformer,
  full VAE decoder, 48x16 RGB PNG. Monolithic modes 0 and 2 each
  compared all 2304 floating RGB channels against an independent
  scalar reference; maximum absolute error 5.329070518200751e-15.
  Both native images exactly matched the independent quantized RGB8
  raster and each other byte for byte.
- Four independent processes per staged route, modes 0 and 30.
  Mode 30 composes span reading, prefix attention, persistent
  projected conditioning and packed weight sidecars. Both latent
  checkpoints are byte-identical between routes. Each step has
  maximum absolute error 2.220446049250313e-16 against the reference.
  The final PNG exactly matches both monolithic PNGs and the
  independent RGB8 raster.
- Negative controls: missing context, wrong projected tensor kind,
  missing sidecar, wrong completed-step header all refused. Decoder
  completed with Qwen, transformer and sidecars moved away. Original
  synthetic asset hashes unchanged; real pack/verify functions used.

The seed is 17. The exact native entry blobs:
creator_klein_static_check.nex cf8818faf8fe897312c34f458d145729b2b2d457;
creator_klein_seeded.nex 11e9ee2aa4c047365acf456245c9043230a4500c;
creator_klein_stage.nex 1beb07a61faeb5cd0377671db0d06b9f398d929d.
The VAE native blobs match the branch (tiles 4de1a0c8467eb3293acddf4da00093d257a5d838,
conv ea843b11de1d45e8b87ae83e8fc7dc84854b941d, attention
318c41e7eab556a268f2ef43a2cb55c6a5396c5f, decoder
d97e60be35ad1ac240d6372ad3d524fb79c087dc).
The local Python driver independently reconstructed the fixture
and reference from the published tests. The dense flow oracle blob
matched 56687f2c679d7125abbd0554e856f817e32fb388; the transcribed
VAE oracle had a different source blob (474b9c78a52bde225735606c683c3519975de84a).
Therefore this is author-side diagnostic evidence, not an assertion
that the exact full repository test harness was executed.

The 2002-byte PNG has SHA-256:
ec66e98482d71b5d6c55ef57c85d5dca89ffa5301db4dc31b885c975b869dd73.
Latent stage 1 SHA-256:
506578b65fa33a71b53556aafa313d98e8ebacfad1d80a0fa2f0621145a25972.
Latent stage 2 SHA-256:
eac5b0a0f74fa10ebb5b83c80df0c55f17659f2672bfcce34d8dc621e30d55cc.

## Durable CI artifact gate

The staged native fixture test now also requires exact RGB8 equality
against the independent decoder, not only PNG equality between native
routes. Export an explicit new directory:

    python3 -B tests/klein_staged_native_check.py /absolute/nex --route run --projected-context --packed-weights --evidence-dir /private/new-evidence

Completed cases contain fixture.png, job.json and evidence.json;
the last file binds runtime identity, source hashes, synthetic asset
hashes, tensor receipts, seed via job, independent context/latent
errors and RGB/PNG checks. A case is incomplete without its manifest.
No overwrite. CI is configured to retain completed synthetic evidence
for 14 days on Linux and Apple Silicon. Publication unit and full
candidate CI are prepared, not yet independently executed in full.

This does not establish image quality, text adherence, real checkpoint
inference, or end-to-end performance on the 4B model. Native Linux
component and composed-fixture tests materially reduce the integration
risk, but the exact current build, full CI and licensed original
checkpoint run remain required. No main, tolerance, or golden changes.
