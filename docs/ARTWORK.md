# Release artwork: evidence before decoration

Every new release should include an original computational plate generated
by a versioned NEX program. One idea must be readable in three seconds and
reward close inspection; the visual language may change between plates
(IGNITION 004 is light on black, FORGE 002 a graphite drafting plate), the
evidence rules below may not.

## What may appear

- A diagram must encode a real algorithm, measured geometry, data, emitted
  instructions or documented architecture. Label schematic views as such.
- Numbers, counts, axes, dimensions and equations must be derived from
  the source computation or a documented reproducible measurement.
- Distinguish calculated, simulated, measured on hardware, and planned.
  Never show planned capabilities as implemented. State units, workload
  and environment for any benchmark; never imply universal superiority.
- Paper texture, hatching, lettering and layout are craft, not technical
  evidence. They must serve readability or describe the construction.
  Do not insert fictional coordinates, irrelevant formulas, imaginary
  instrumentation or random pseudo-code to fill space.

## Release gate

1. Commit the NEX source, output, exact reproduction command and a short
   explanation of every technical panel.
2. Reproduce twice on the same environment; compare output bytes.
3. Independently validate the data represented, not just the visual file.
   For example, FORGE's tree edges, leaf counts and depth histogram must
   agree with the Fibonacci recurrence.
4. Record the version and execution path. A drawing produced on the VM
   does not demonstrate that its renderer runs on the native backend.
5. Inspect the rendered composition. A passing test is not a substitute
   for visual quality. Preserve old release assets rather than silently
   replacing historical checksums.

No external image may be presented as output produced by NEX.
